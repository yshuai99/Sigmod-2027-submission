import argparse


def get_args_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--model_type",
        default="paie",
        choices=["paie", "base"],
        type=str,
        help="which types of model you would use. model with multi-prompt(paie) or single-prompt(base)",
    )
    parser.add_argument(
        "--model_name_or_path",
        default="",
        type=str,
        help="pre-trained language model",
    )
    parser.add_argument(
        "--dataset_type",
        default="OEE_CFC",
        choices=["ace_eeqa", "rams", "OEE_CFC", "wikievent"],
        type=str,
        help="dataset type. Both sentence-level(ace_eeqa) and document-level(rams/wikievent)",
    )
    parser.add_argument(
        "--role_path",
        default="./data/dset_meta/description_OEE_CFC.csv",
        type=str,
        help="a file containing all role names. Read it to access all argument roles of this dataset",
    )
    parser.add_argument(
        "--prompt_path",
        default="./data/prompts/prompts_OEE_CFC_specific_continuous.csv",
        type=str,
        help="a file containing all prompts we use for this dataset",
    )
    parser.add_argument(
        "--output_dir",
        default="./outputs_res",
        type=str,
        help="output folder storing checkpoint and all sorts of log files",
    )
    parser.add_argument(
        "--keep_ratio",
        default=1.0,
        type=float,
        help="The ratio of remaining traning samples. We drop the others. Used in Few-shot setting.",
    )
    parser.add_argument(
        "--inference_only",
        default=False,
        action="store_true",
        help="The model will inference directly without training if it were set as True",
    )

    parser.add_argument("--pad_mask_token", default=0, type=int, help="padding token id")
    parser.add_argument("--logging_steps", default=100, type=int, help="step intervals for outputting log files")
    parser.add_argument("--eval_steps", default=500, type=int, help="step intervals for validation")
    parser.add_argument(
        "--max_span_length",
        default=30,
        type=int,
        help="a heuristic constraint: the maximum length of extracted arguments",
    )
    parser.add_argument("--batch_size", default=4, type=int, help="batch size during training. with BP")
    parser.add_argument("--infer_batch_size", default=32, type=int, help="batch size during inference. without BP")
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument("--max_enc_seq_length", default=600, type=int, help="maximum length for context")
    parser.add_argument(
        "--window_size",
        default=250,
        type=int,
        help="for document exceeding the length constraint, add a window centering at the trigger word and drop words outside this window",
    )
    parser.add_argument(
        "--context_representation",
        default="decoder",
        choices=["encoder", "decoder"],
        type=str,
        help="whether use the full BART (decoder) or only BART-encoder (encoder) to represent the context.",
    )

    parser.add_argument("--learning_rate", default=6e-5, type=float)
    parser.add_argument(
        "--logic_learning_rate",
        default=None,
        type=float,
        help="The initial learning rate for logic graph parameters. If None, uses learning_rate.",
    )
    parser.add_argument("--weight_decay", default=0.01, type=float)
    parser.add_argument("--adam_epsilon", default=1e-8, type=float)
    parser.add_argument("--max_grad_norm", default=5.0, type=float)
    parser.add_argument("--max_steps", default=10000, type=int)
    parser.add_argument("--warmup_steps", default=0.1, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="cuda", type=str)

    parser.add_argument(
        "--inference_model_path",
        default="./exps/rams_exp_0306_3/42/2e-5/checkpoint",
        type=str,
        help="The path of checkpoint used for inference.",
    )
    parser.add_argument("--max_dec_seq_length", default=20, type=int, help="maximum length for single prompt")
    parser.add_argument("--max_span_num", default=1, type=int, help="maximum arguments extracted for one role.")
    parser.add_argument(
        "--th_delta",
        default=.0,
        type=float,
        help="threshold controlling whether accept a candiate span as argument or not",
    )
    parser.add_argument("--max_prompt_seq_length", default=300, type=int, help="maximum length for multi-prompt")
    parser.add_argument(
        "--matching_method_train",
        default="max",
        choices=["max", "accurate"],
        type=str,
        help="start/end token matching method during training.",
    )
    parser.add_argument(
        "--bipartite",
        dest="bipartite",
        default=True,
        action="store_true",
        help="whether use bipartite matching loss during training or not.",
    )
    parser.add_argument(
        "--no_bipartite",
        dest="bipartite",
        action="store_false",
        help="disable bipartite matching loss during training.",
    )

    parser.add_argument(
        "--offline_cache_dir",
        default="./data/strategy_cache_feature1",
        type=str,
        help="Base directory for offline prior cache files.",
    )
    parser.add_argument(
        "--offline_prior_path",
        default="",
        type=str,
        help="Path to offline prior pkl. Empty means using {offline_cache_dir}/{dataset_type}/offline_prior.pkl.",
    )
    parser.add_argument(
        "--offline_smooth",
        default=1.0,
        type=float,
        help="Additive smoothing for offline prior statistics.",
    )
    parser.add_argument(
        "--offline_epsilon",
        default=1e-8,
        type=float,
        help="Numerical epsilon for logit/NPMI computations.",
    )
    parser.add_argument(
        "--rebuild_offline_prior",
        default=False,
        action="store_true",
        help="Rebuild offline prior cache when missing.",
    )
    parser.add_argument(
        "--npmi_threshold",
        default=0.1,
        type=float,
        help="Runtime graph pruning threshold on |NPMI|.",
    )
    parser.add_argument(
        "--dump_graph_path",
        default="",
        type=str,
        help="Path to dump graph structures during training for debugging. Empty means disabled.",
    )

    parser.add_argument(
        "--dual_stream",
        dest="dual_stream",
        default=True,
        action="store_true",
        help="Enable dual-stream (semantic+logic) iterative updates.",
    )
    parser.add_argument(
        "--no_dual_stream",
        dest="dual_stream",
        action="store_false",
        help="Disable dual-stream and fallback to baseline slot scoring.",
    )
    parser.add_argument(
        "--num_decoder_layers",
        default=1,
        type=int,
        help="Number of iterative layers. Tied 1:1 with reasoning rounds.",
    )
    parser.add_argument(
        "--init_decoder_from_pretrained",
        default=True,
        type=lambda x: (str(x).lower() == "true"),
        help="Whether to initialize iterative decoder layers from pre-trained BART decoder weights.",
    )
    parser.add_argument("--alpha", default=1.0, type=float, help="Weight for event-role statistical prior logits.")
    parser.add_argument("--beta", default=1.0, type=float, help="Weight for semantic graph message in E_in.")
    parser.add_argument("--gamma", default=1.0, type=float, help="Weight for token activation scalar v_i in logic initialization.")
    parser.add_argument(
        "--lambda_max",
        default=1.0,
        type=float,
        help="Learnable global evidence strength (shared by graph/span).",
    )
    parser.add_argument(
        "--evidence_mix",
        default=0.5,
        type=float,
        help="Fixed mix f(t) for graph vs span evidence (0..1).",
    )
    parser.add_argument(
        "--evidence_schedule",
        default="fixed",
        choices=["fixed", "linear", "cosine"],
        type=str,
        help="How graph/span evidence weights evolve across rounds.",
    )
    parser.add_argument(
        "--spatial_modulation",
        action="store_true",
        default=False,
        help="Enable Feature 7.1: Logic-guided Spatial Feature Modulation (Searchlight).",
    )
    parser.add_argument(
        "--logic_state_decay",
        default=0.9,
        type=float,
        help="Decay factor for logic state across iterative rounds to prevent logit explosion.",
    )
    parser.add_argument("--logic_temperature", default=1.0, type=float, help="Temperature for logic softmax distribution.")
    parser.add_argument(
        "--logic_epsilon",
        default=1e-8,
        type=float,
        help="Numerical epsilon used in probability/logit conversions of logic branch.",
    )

    parser.add_argument("--logic_loss_weight", default=1.0, type=float, help="Weight for logic-branch supervision.")
    parser.add_argument("--span_loss_weight", default=1.0, type=float, help="Weight for span supervision.")
    parser.add_argument(
        "--round_weighting",
        default="linear",
        choices=["linear", "uniform"],
        type=str,
        help="How to weight losses across iterative rounds.",
    )
    parser.add_argument(
        "--role_presence_threshold",
        default=-1.0,
        type=float,
        help="If >= 0, inference forces null spans when P(role present) is below this threshold.",
    )
    parser.add_argument(
        "--decode_round",
        default="last",
        type=str,
        help="Which round to decode at inference. Use 'last', 'first', or a 1-based round index.",
    )

    args = parser.parse_args()

    if args.inference_only:
        args.output_dir = "/".join(args.inference_model_path.split("/")[:-1])
    return args
