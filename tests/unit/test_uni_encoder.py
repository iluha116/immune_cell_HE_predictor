from immune_morphology.encoders.uni import (
    UNIEncoder,
    _fingerprint_preprocessing,
)


def test_preprocessing_fingerprint_normalizes_equivalent_values() -> None:
    configured = {
        "input_size": (3, 224, 224),
        "crop_pct": 1.0,
        "mean": (0.485, 0.456, 0.406),
    }
    resolved = {
        "input_size": [3, 224, 224],
        "crop_pct": 1,
        "mean": [0.485, 0.456, 0.406],
    }

    assert _fingerprint_preprocessing(configured) == _fingerprint_preprocessing(
        resolved
    )


def test_uni_encoder_metadata_is_available_without_loading_model() -> None:
    encoder = UNIEncoder(device="cpu")

    assert encoder.metadata.name == "uni_v1"
    assert encoder.metadata.embedding_dim == 1024
    assert encoder._model is None
