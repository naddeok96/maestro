"""Model factory for MAESTRO experiments."""

from .bilstm_tagger import BiLSTMTagger
from .cnn_medium import MediumCNN
from .cnn_small import SmallCNN
from .tiny_yolo import TinyYoloDetector


def get_model(config):
    """Instantiate model based on config."""
    name = config.get("model", {}).get("name")
    dataset_cfg = config.get("dataset", {})
    if name == "small_cnn":
        num_classes = dataset_cfg.get("num_classes", 10)
        in_channels = dataset_cfg.get("num_channels", 1)
        return SmallCNN(num_classes=num_classes, in_channels=in_channels)
    if name == "medium_cnn":
        num_classes = dataset_cfg.get("num_classes", 10)
        in_channels = dataset_cfg.get("num_channels", 3)
        dropout = config.get("model", {}).get("dropout", 0.3)
        return MediumCNN(num_classes=num_classes, in_channels=in_channels, dropout=dropout)
    elif name == "tiny_yolo":
        num_classes = dataset_cfg.get("num_classes", 3)
        model_cfg = config.get("model", {})
        width_mult = model_cfg.get("width_mult", 1.0)
        extra_block = model_cfg.get("extra_block", False)
        return TinyYoloDetector(num_classes=num_classes, width_mult=width_mult, extra_block=extra_block)
    elif name == "bilstm_tagger":
        vocab_size = dataset_cfg.get("vocab_size")
        num_tags = dataset_cfg.get("num_tags")
        if vocab_size is None or num_tags is None:
            raise ValueError("vocab_size and num_tags must be provided for bilstm_tagger")
        model_cfg = config.get("model", {})
        training_cfg = config.get("training", {})
        embedding_dim = model_cfg.get("embedding_dim", dataset_cfg.get("embedding_dim", 100))
        hidden_size = model_cfg.get("hidden_size", dataset_cfg.get("hidden_size", 128))
        num_layers = model_cfg.get("num_layers", 2)
        dropout = model_cfg.get("dropout", 0.3)
        embedding_dropout = model_cfg.get(
            "embedding_dropout",
            training_cfg.get("embedding_dropout", 0.3),
        )
        recurrent_dropout = model_cfg.get(
            "recurrent_dropout",
            training_cfg.get("recurrent_dropout", 0.2),
        )
        use_crf = model_cfg.get("use_crf", False)
        return BiLSTMTagger(
            vocab_size=vocab_size,
            num_tags=num_tags,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            embedding_dropout=embedding_dropout,
            recurrent_dropout=recurrent_dropout,
            padding_idx=dataset_cfg.get("padding_idx", 0),
            use_crf=use_crf,
        )
    raise ValueError(f"Unsupported model: {name}")


__all__ = ["get_model", "SmallCNN", "MediumCNN", "TinyYoloDetector", "BiLSTMTagger"]
