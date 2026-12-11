"""Project DICOM headers onto the attributes needed by the CT importer."""

from copy import deepcopy

from pydicom.dataset import Dataset
from pydicom.uid import UID, generate_uid

_INSTANCE_UID_TAGS = (
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "FrameOfReferenceUID",
    "SOPInstanceUID",
)

CT_HEADER_TAGS = (
    *_INSTANCE_UID_TAGS,
    "SOPClassUID",
    "Modality",
    "ImageType",
    "NumberOfFrames",
    "TemporalPositionIdentifier",
    "NumberOfTemporalPositions",
    "BurnedInAnnotation",
    "BodyPartExamined",
    "Rows",
    "Columns",
    "SamplesPerPixel",
    "PhotometricInterpretation",
    "PixelSpacing",
    "SpacingBetweenSlices",
    "ImageOrientationPatient",
    "ImagePositionPatient",
    "AnatomicalOrientationType",
    "RescaleSlope",
    "RescaleIntercept",
    "RescaleType",
    "MultienergyCTAcquisition",
)


def anonymize_ct_header(source: Dataset, uid_map: dict[UID, UID]) -> Dataset:
    """Return a working CT header with instance UIDs replaced.

    Reuse the in-memory UID map for every slice in one import. File metadata,
    private tags, sequences and other tags outside the allowlist are discarded.
    Raises ValueError for invalid instance UIDs.
    """
    header = Dataset()
    for name in CT_HEADER_TAGS:
        if name in source and name not in _INSTANCE_UID_TAGS:
            header.add(deepcopy(source[name]))
    for name in _INSTANCE_UID_TAGS:
        if name not in source:
            continue
        original = source[name].value
        if original in (None, ""):
            header.add_new(source[name].tag, "UI", "")
            continue
        if not isinstance(original, UID) or not original.is_valid:
            raise ValueError(f"invalid {name}")
        if original not in uid_map:
            uid_map[original] = generate_uid(prefix=None)
        header.add_new(source[name].tag, "UI", uid_map[original])
    return header
