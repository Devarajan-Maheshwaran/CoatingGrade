"""Dataset registry and loader errors."""
from __future__ import annotations


class DatasetNotAvailable(FileNotFoundError):
    """Raised when a dataset is not downloaded at the expected path.

    The message always includes the expected path and the download
    instructions recorded in the registry.
    """

    def __init__(
        self,
        dataset_id: str,
        expected_path: str,
        *,
        download_url: str = "",
        doi: str | None = None,
        instructions: str = "",
        reason: str = "",
    ) -> None:
        self.dataset_id = dataset_id
        self.expected_path = str(expected_path)
        self.download_url = download_url
        self.doi = doi
        self.instructions = instructions
        self.reason = reason
        detail = reason or "dataset files are not present"
        lines = [
            f"DatasetNotAvailable: dataset {dataset_id!r} is not available ({detail}).",
            f"Expected path: {self.expected_path}",
        ]
        if download_url:
            lines.append(f"Download URL: {download_url}")
        if doi:
            lines.append(f"DOI: {doi}")
        if instructions:
            lines.append(f"Download instructions: {instructions}")
        super().__init__("\n".join(lines))
