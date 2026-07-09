import sys
sys.path.append("../")
import copy
import logging
import os
import pickle

from transformers import BartConfig, BartTokenizerFast
from transformers import AdamW, get_linear_schedule_with_warmup

from .paie import PAIE
from .single_prompt import BartSingleArg
from utils import EXTERNAL_TOKENS
from processors.processor_multiarg import MultiargProcessor
from strategy_analysis.build_strategy_offline_cache import build_offline_prior_cache, _DATASET_DIR as _OFFLINE_DATASET_DIR

logger = logging.getLogger(__name__)


MODEL_CLASSES = {
    "paie": (BartConfig, PAIE, BartTokenizerFast),
    "base": (BartConfig, BartSingleArg, BartTokenizerFast),
}


def _load_offline_prior(args):
    cache_path = args.offline_prior_path
    if not cache_path:
        cache_path = os.path.join(
            getattr(args, "offline_cache_dir", "./data/strategy_cache_feature1"),
            args.dataset_type,
            "offline_prior.pkl",
        )
        args.offline_prior_path = cache_path

    train_file = getattr(args, "train_file", "")
    if not train_file and args.dataset_type in _OFFLINE_DATASET_DIR:
        train_file = _OFFLINE_DATASET_DIR[args.dataset_type]["train_file"]

    if not os.path.exists(cache_path):
        if not args.rebuild_offline_prior:
            raise FileNotFoundError(
                f"Offline prior cache not found at {cache_path}. "
                "Please provide --offline_prior_path or set --rebuild_offline_prior."
            )

        logger.info("Offline prior cache missing. Building at %s", cache_path)
        build_offline_prior_cache(
            dataset_type=args.dataset_type,
            role_path=args.role_path,
            train_file=train_file,
            output_path=cache_path,
            smooth=args.offline_smooth,
            epsilon=args.offline_epsilon,
        )

    with open(cache_path, "rb") as f:
        offline_prior = pickle.load(f)

    logger.info(
        "Loaded offline prior cache: path=%s, version=%s, npmi_threshold=%s",
        cache_path,
        offline_prior.get("version", "unknown"),
        args.npmi_threshold,
    )
    return offline_prior


def build_model(args, model_type):
    config_class, model_class, tokenizer_class = MODEL_CLASSES[model_type]
    if args.inference_only:
        config = config_class.from_pretrained(args.inference_model_path)
    else:
        config = config_class.from_pretrained(args.model_name_or_path)
    config.model_name_or_path = args.model_name_or_path
    config.device = args.device
    config.context_representation = args.context_representation

    config.max_enc_seq_length = args.max_enc_seq_length
    config.max_dec_seq_length = args.max_dec_seq_length
    config.max_prompt_seq_length = args.max_prompt_seq_length
    config.max_span_length = args.max_span_length

    config.bipartite = args.bipartite
    config.matching_method_train = args.matching_method_train

    config.dual_stream = args.dual_stream
    config.alpha = args.alpha
    config.beta = args.beta
    config.gamma = args.gamma
    config.lambda_max = args.lambda_max
    config.evidence_mix = args.evidence_mix
    config.evidence_schedule = args.evidence_schedule
    config.spatial_modulation = args.spatial_modulation
    config.logic_temperature = args.logic_temperature
    config.logic_epsilon = args.logic_epsilon
    config.logic_loss_weight = args.logic_loss_weight
    config.span_loss_weight = args.span_loss_weight
    config.round_weighting = args.round_weighting
    config.role_presence_threshold = args.role_presence_threshold
    config.decode_round = args.decode_round
    config.npmi_threshold = args.npmi_threshold
    config.dump_graph_path = args.dump_graph_path
    config.logic_state_decay = args.logic_state_decay
    config.num_decoder_layers = args.num_decoder_layers
    config.init_decoder_from_pretrained = args.init_decoder_from_pretrained

    tokenizer = tokenizer_class.from_pretrained(args.model_name_or_path, add_special_tokens=True)
    offline_prior = _load_offline_prior(args) if model_type == "paie" else {}

    load_path = args.inference_model_path if args.inference_only else args.model_name_or_path
    if model_type == "paie":
        model = model_class.from_pretrained(
            load_path,
            from_tf=bool(".ckpt" in load_path),
            config=config,
            offline_prior=offline_prior,
        )
    else:
        model = model_class.from_pretrained(
            load_path,
            from_tf=bool(".ckpt" in load_path),
            config=config,
        )

    if model_type == "paie" and config.init_decoder_from_pretrained:
        num_pretrained_layers = len(model.model.decoder.layers)
        start_idx = max(0, num_pretrained_layers - model.num_decoder_layers)
        logger.info(
            "Syncing pretrained weights from BART decoder layers %d to %d to iterative decoder layers...",
            start_idx,
            num_pretrained_layers - 1,
        )
        for i in range(model.num_decoder_layers):
            source_layer_idx = start_idx + i
            model.iter_decoder[i].load_state_dict(model.model.decoder.layers[source_layer_idx].state_dict())

    new_token_list = copy.deepcopy(EXTERNAL_TOKENS)
    prompts = MultiargProcessor._read_prompt_group(args.prompt_path)
    for _, prompt in prompts.items():
        for token in prompt.split():
            if token.startswith("<") and token.endswith(">") and token not in new_token_list:
                new_token_list.append(token)
    tokenizer.add_tokens(new_token_list)
    logger.info("Add tokens: %s", new_token_list)
    model.resize_token_embeddings(len(tokenizer))

    if args.inference_only:
        optimizer, scheduler = None, None
    else:
        no_decay = ["bias", "LayerNorm.weight"]
        logic_lr = args.logic_learning_rate if args.logic_learning_rate is not None else args.learning_rate

        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and n.startswith("model.")],
                "weight_decay": args.weight_decay,
                "lr": args.learning_rate,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay) and n.startswith("model.")],
                "weight_decay": 0.0,
                "lr": args.learning_rate,
            },
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and not n.startswith("model.")],
                "weight_decay": args.weight_decay,
                "lr": logic_lr,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay) and not n.startswith("model.")],
                "weight_decay": 0.0,
                "lr": logic_lr,
            },
        ]
        optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=args.max_steps * args.warmup_steps,
            num_training_steps=args.max_steps,
        )

    return model, tokenizer, optimizer, scheduler
