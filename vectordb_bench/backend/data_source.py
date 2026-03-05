import logging
import pathlib
import typing
from abc import ABC, abstractmethod
from enum import Enum

from tqdm import tqdm

from vectordb_bench import config

logging.getLogger("s3fs").setLevel(logging.CRITICAL)

log = logging.getLogger(__name__)

DatasetReader = typing.TypeVar("DatasetReader")


class DatasetSource(Enum):
    S3 = "S3"
    AliyunOSS = "AliyunOSS"

    def reader(self) -> DatasetReader:
        if self == DatasetSource.S3:
            return AwsS3Reader()

        if self == DatasetSource.AliyunOSS:
            return AliyunOSSReader()

        return None


class DatasetReader(ABC):
    source: DatasetSource
    remote_root: str

    @abstractmethod
    def read(self, dataset: str, files: list[str], local_ds_root: pathlib.Path):
        """read dataset files from remote_root to local_ds_root,

        Args:
            dataset(str): for instance "sift_small_500k"
            files(list[str]):  all filenames of the dataset
            local_ds_root(pathlib.Path): whether to write the remote data.
        """

    @abstractmethod
    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        pass


class AliyunOSSReader(DatasetReader):
    source: DatasetSource = DatasetSource.AliyunOSS
    remote_root: str = config.ALIYUN_OSS_URL

    def __init__(self):
        import oss2

        self.oss2 = oss2
        self.bucket = oss2.Bucket(oss2.AnonymousAuth(), self.remote_root, "benchmark", True)

    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        info = self.bucket.get_object_meta(remote.as_posix())

        # check size equal
        remote_size, local_size = info.content_length, local.stat().st_size
        if remote_size != local_size:
            log.info(f"local file: {local} size[{local_size}] not match with remote size[{remote_size}]")
            return False

        return True

    def _download_file(self, remote_file: pathlib.PurePosixPath, local_file: pathlib.Path):
        """使用 oss2.resumable_download 下载单个文件，支持断点续传和多线程分片"""
        import oss2

        remote_size = self.bucket.get_object_meta(remote_file.as_posix()).content_length
        log.info(f"Downloading {remote_file.name} ({remote_size / 1024**3:.2f} GB) -> {local_file}")

        pbar = tqdm(
            total=remote_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=remote_file.name,
            leave=True,
        )
        last_consumed = [0]

        def progress_callback(consumed, total):
            delta = consumed - last_consumed[0]
            pbar.update(delta)
            last_consumed[0] = consumed

        store = oss2.ResumableDownloadStore(root=str(local_file.parent / ".oss_checkpoint"))
        max_retries = 10
        for attempt in range(1, max_retries + 1):
            try:
                oss2.resumable_download(
                    self.bucket,
                    remote_file.as_posix(),
                    str(local_file.absolute()),
                    multiget_threshold=10 * 1024 * 1024,   # 10 MB 以上走分片
                    part_size=256 * 1024 * 1024,            # 每片 256 MB
                    num_threads=4,                          # 4 线程并行
                    progress_callback=progress_callback,
                    store=store,
                )
                break  # 成功则退出重试循环
            except Exception as e:
                if attempt < max_retries:
                    log.warning(f"Download interrupted (attempt {attempt}/{max_retries}), retrying from checkpoint: {e}")
                else:
                    pbar.close()
                    raise
        pbar.close()
        log.info(f"Finished downloading {remote_file.name}")

    def read(self, dataset: str, files: list[str], local_ds_root: pathlib.Path):
        downloads = []
        if not local_ds_root.exists():
            log.info(f"local dataset root path not exist, creating it: {local_ds_root}")
            local_ds_root.mkdir(parents=True)
            downloads = [
                (
                    pathlib.PurePosixPath("benchmark", dataset, f),
                    local_ds_root.joinpath(f),
                )
                for f in files
            ]

        else:
            for file in files:
                remote_file = pathlib.PurePosixPath("benchmark", dataset, file)
                local_file = local_ds_root.joinpath(file)

                if not local_file.exists():
                    log.info(f"local file: {local_file} not exist; add to downloading list")
                    downloads.append((remote_file, local_file))
                else:
                    try:
                        if not self.validate_file(remote_file, local_file):
                            log.info(f"local file: {local_file} not match with remote: {remote_file}; add to downloading list")
                            downloads.append((remote_file, local_file))
                    except Exception as e:
                        log.warning(f"Failed to validate remote file {remote_file} (network unreachable?), assuming local file is valid: {e}")
                        continue

        if len(downloads) == 0:
            return

        log.info(f"Start to downloading files, total count: {len(downloads)}")
        for remote_file, local_file in downloads:
            self._download_file(remote_file, local_file)
        log.info(f"Succeed to download all files, downloaded file count = {len(downloads)}")


class AwsS3Reader(DatasetReader):
    source: DatasetSource = DatasetSource.S3
    remote_root: str = config.AWS_S3_URL

    def __init__(self):
        import s3fs

        self.fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})

    def ls_all(self, dataset: str):
        dataset_root_dir = pathlib.Path(self.remote_root, dataset)
        log.info(f"listing dataset: {dataset_root_dir}")
        names = self.fs.ls(dataset_root_dir)
        for n in names:
            log.info(n)
        return names

    def read(self, dataset: str, files: list[str], local_ds_root: pathlib.Path):
        downloads = []
        if not local_ds_root.exists():
            log.info(f"local dataset root path not exist, creating it: {local_ds_root}")
            local_ds_root.mkdir(parents=True)
            downloads = [pathlib.PurePosixPath(self.remote_root, dataset, f) for f in files]

        else:
            for file in files:
                remote_file = pathlib.PurePosixPath(self.remote_root, dataset, file)
                local_file = local_ds_root.joinpath(file)

                if (not local_file.exists()) or (not self.validate_file(remote_file, local_file)):
                    log.info(f"local file: {local_file} not match with remote: {remote_file}; add to downloading list")
                    downloads.append(remote_file)

        if len(downloads) == 0:
            return

        log.info(f"Start to downloading files, total count: {len(downloads)}")
        for s3_file in tqdm(downloads):
            log.debug(f"downloading file {s3_file} to {local_ds_root}")
            self.fs.download(s3_file, local_ds_root.as_posix())

        log.info(f"Succeed to download all files, downloaded file count = {len(downloads)}")

    def validate_file(self, remote: pathlib.Path, local: pathlib.Path) -> bool:
        # info() uses ls() inside, maybe we only need to ls once
        info = self.fs.info(remote)

        # check size equal
        remote_size, local_size = info.get("size"), local.stat().st_size
        if remote_size != local_size:
            log.info(f"local file: {local} size[{local_size}] not match with remote size[{remote_size}]")
            return False

        return True
