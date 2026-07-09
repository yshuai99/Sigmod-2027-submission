# paie model
import logging
import math
import torch
import torch.nn as nn
from transformers.models.bart.modeling_bart import BartModel, BartPretrainedModel, BartDecoderLayer
from utils import hungarian_matcher, get_best_span, get_best_span_simple

logger = logging.getLogger(__name__)


class PAIE(BartPretrainedModel):
    def __init__(self, config, offline_prior=None):
        super().__init__(config)
        self.config = config
        self.model = BartModel(config)
        self.w_prompt_start = nn.Parameter(torch.rand(config.d_model, ))
        self.w_prompt_end = nn.Parameter(torch.rand(config.d_model, ))

        self.model._init_weights(self.w_prompt_start)
        self.model._init_weights(self.w_prompt_end)
        self.loss_fct = nn.CrossEntropyLoss(reduction='sum')

        self.offline_prior = offline_prior if offline_prior is not None else {}
        self.npmi_threshold = getattr(config, "npmi_threshold", 0.1)
        self._runtime_graph_cache = {}
        self._graph_stats_logged = False
        self._dual_stream_debug_logged = False
        self._feature3_infer_logged = False
        self.latest_loss_stats = {}

        self.dual_stream = getattr(self.config, "dual_stream", True)

        self.num_decoder_layers = int(getattr(self.config, "num_decoder_layers", 1))
        self.iter_rounds = self.num_decoder_layers
        self.iter_decoder = nn.ModuleList([BartDecoderLayer(config) for _ in range(self.num_decoder_layers)])

        self.alpha = nn.Parameter(torch.tensor(float(getattr(self.config, "alpha", 1.0))))
        self.beta = nn.Parameter(torch.tensor(float(getattr(self.config, "beta", 1.0))))
        self.gamma = nn.Parameter(torch.tensor(float(getattr(self.config, "gamma", 1.0))))
        self.lambda_max = nn.Parameter(torch.tensor(float(getattr(self.config, "lambda_max", 1.0))))
        self.evidence_mix = min(max(float(getattr(self.config, "evidence_mix", 0.5)), 0.0), 1.0)
        self.evidence_schedule = str(getattr(self.config, "evidence_schedule", "fixed")).lower()
        self.spatial_modulation = getattr(self.config, "spatial_modulation", False)
        self.logic_temperature = max(float(getattr(self.config, "logic_temperature", 1.0)), 1e-4)

        self.logic_eps = max(float(getattr(self.config, "logic_epsilon", 1e-4)), 1e-4)
        self.logic_loss_weight = float(getattr(self.config, "logic_loss_weight", 1.0))
        self.span_loss_weight = float(getattr(self.config, "span_loss_weight", 1.0))
        self.round_weighting = getattr(self.config, "round_weighting", "linear")
        self.role_presence_threshold = float(getattr(self.config, "role_presence_threshold", -1.0))
        self.decode_round = str(getattr(self.config, "decode_round", "last"))
        self.logic_state_decay = float(getattr(self.config, "logic_state_decay", 1.0))

        self.W_val = nn.Parameter(torch.eye(config.d_model))

        global_transition_default_tensor = torch.tensor(
            self._global_transition_default(),
            dtype=torch.float32,
        )
        self.register_buffer("global_transition_default_tensor", global_transition_default_tensor)
        self._init_dual_stream_prior_params()

    def _init_dual_stream_prior_params(self):
        self.edge_to_idx = {}
        transition_values = []
        for event_type, src_map in self._role_pair_stats_map().items():
            event_type = self._canonical_event_type(event_type)
            for src_role, dst_map in src_map.items():
                for dst_role, stats in dst_map.items():
                    key = (event_type, src_role, dst_role)
                    if key in self.edge_to_idx:
                        continue
                    self.edge_to_idx[key] = len(transition_values)
                    transition_values.append(stats.get("transition_matrix", self._global_transition_default()))
        if transition_values:
            transition_tensor = torch.tensor(transition_values, dtype=torch.float32)
        else:
            transition_tensor = torch.zeros((0, 2, 2), dtype=torch.float32)
        self.W_RR_all = nn.Parameter(transition_tensor)

        self.event_role_to_idx = {}
        prior_values = []
        for event_type, role_map in self._event_role_prior_map().items():
            event_type = self._canonical_event_type(event_type)
            for role, prior in role_map.items():
                key = (event_type, role)
                if key in self.event_role_to_idx:
                    continue
                self.event_role_to_idx[key] = len(prior_values)
                prior_values.append(prior)
        if prior_values:
            prior_tensor = torch.tensor(prior_values, dtype=torch.float32)
        else:
            prior_tensor = torch.zeros((0, 2), dtype=torch.float32)
        self.event_role_prior_bias = nn.Parameter(prior_tensor)

    @staticmethod
    def _canonical_event_type(event_type):
        if not event_type:
            return event_type
        return event_type.replace(":", ".")

    def _event_role_prior_map(self):
        return self.offline_prior.get("event_role_logit_prior", {})

    def _role_pair_stats_map(self):
        return self.offline_prior.get("role_pair_stats", {})

    def _global_transition_default(self):
        return self.offline_prior.get("global_role_transition_default", [[0.5, 0.5], [0.5, 0.5]])

    def _lookup_role_prior(self, event_type, role):
        event_type = self._canonical_event_type(event_type)
        event_map = self._event_role_prior_map().get(event_type, {})
        if role in event_map:
            return event_map[role]
        return [0.0, 0.0]

    def _lookup_role_pair_stats(self, event_type, src_role, dst_role):
        event_type = self._canonical_event_type(event_type)
        pair_map = self._role_pair_stats_map().get(event_type, {})
        src_map = pair_map.get(src_role, {})
        if dst_role in src_map:
            return src_map[dst_role]
        return {
            "transition_matrix": self._global_transition_default(),
            "npmi": 0.0,
            "count": 0,
        }

    def _get_runtime_pruned_graph(self, event_type, roles):
        cache_key = (self._canonical_event_type(event_type), tuple(roles), float(self.npmi_threshold))
        if cache_key in self._runtime_graph_cache:
            return self._runtime_graph_cache[cache_key]

        total_edges = len(roles) * len(roles)
        active_edges = 0
        edges = {}
        for src_role in roles:
            edges[src_role] = {}
            for dst_role in roles:
                pair_stats = self._lookup_role_pair_stats(event_type, src_role, dst_role)
                npmi = pair_stats["npmi"]
                is_active = abs(npmi) >= self.npmi_threshold
                if is_active:
                    active_edges += 1
                    edges[src_role][dst_role] = pair_stats

        graph_info = {
            "active_edges": active_edges,
            "total_edges": total_edges,
            "edges": edges,
        }
        self._runtime_graph_cache[cache_key] = graph_info
        return graph_info

    def _log_runtime_graph_sparsity(self, list_event_types, list_roles):
        if self._graph_stats_logged:
            return
        if list_event_types is None:
            return
        try:
            total_edges = 0
            active_edges = 0
            for event_type, roles in zip(list_event_types, list_roles):
                graph_info = self._get_runtime_pruned_graph(event_type, roles)
                total_edges += graph_info["total_edges"]
                active_edges += graph_info["active_edges"]

            if total_edges > 0:
                logger.info(
                    "Offline prior runtime pruning: threshold=%s active_edges=%d total_edges=%d sparsity=%.4f",
                    self.npmi_threshold,
                    active_edges,
                    total_edges,
                    1.0 - (active_edges / total_edges),
                )
            else:
                logger.info(
                    "Offline prior runtime pruning: threshold=%s active_edges=0 total_edges=0",
                    self.npmi_threshold,
                )
            self._graph_stats_logged = True
        except Exception as ex:
            logger.warning("Failed to log runtime graph sparsity: %s", ex)

    def _lookup_transition_matrix_tensor(self, event_type, src_role, dst_role, device, dtype):
        key = (self._canonical_event_type(event_type), src_role, dst_role)
        idx = self.edge_to_idx.get(key, None)
        if idx is not None and self.W_RR_all.size(0) > 0:
            return self.W_RR_all[idx].to(dtype=dtype)
        return self.global_transition_default_tensor.to(device=device, dtype=dtype)

    def _get_event_role_prior_tensor(self, event_type, roles, device, dtype):
        event_type = self._canonical_event_type(event_type)
        role_priors = []
        for role in roles:
            idx = self.event_role_to_idx.get((event_type, role), None)
            if idx is not None and self.event_role_prior_bias.size(0) > 0:
                role_priors.append(self.event_role_prior_bias[idx].to(dtype=dtype))
            else:
                role_priors.append(
                    torch.tensor(
                        self._lookup_role_prior(event_type, role),
                        device=device,
                        dtype=dtype,
                    )
                )
        if role_priors:
            return torch.stack(role_priors, dim=0)
        return torch.zeros((0, 2), device=device, dtype=dtype)

    def _extract_role_anchors(self, decoder_prompt_output, arg_joint_prompt, roles):
        anchors = []
        for role in roles:
            if role not in arg_joint_prompt:
                anchors.append(torch.zeros(self.config.d_model, device=decoder_prompt_output.device, dtype=decoder_prompt_output.dtype))
                continue

            prompt_slots = arg_joint_prompt[role]
            spans = []
            for (p_start, p_end) in zip(prompt_slots['tok_s'], prompt_slots['tok_e']):
                span_emb = decoder_prompt_output[p_start:p_end]
                if span_emb.size(0) > 0:
                    spans.append(torch.mean(span_emb, dim=0))

            if spans:
                anchors.append(torch.mean(torch.stack(spans), dim=0))
            else:
                anchors.append(torch.zeros(self.config.d_model, device=decoder_prompt_output.device, dtype=decoder_prompt_output.dtype))

        if anchors:
            return torch.stack(anchors)
        return torch.zeros((0, self.config.d_model), device=decoder_prompt_output.device, dtype=decoder_prompt_output.dtype)

    def _collect_active_edge_tensors(self, event_type, roles, device, dtype):
        graph_info = self._get_runtime_pruned_graph(event_type, roles)
        role_to_idx = {role: idx for idx, role in enumerate(roles)}
        src_indices = []
        dst_indices = []
        trans_mats = []
        for src_role, dst_map in graph_info["edges"].items():
            src_idx = role_to_idx.get(src_role, None)
            if src_idx is None:
                continue
            for dst_role in dst_map:
                dst_idx = role_to_idx.get(dst_role, None)
                if dst_idx is None:
                    continue
                src_indices.append(src_idx)
                dst_indices.append(dst_idx)
                trans_mats.append(self._lookup_transition_matrix_tensor(event_type, src_role, dst_role, device, dtype))

        if not src_indices:
            empty_idx = torch.zeros((0,), dtype=torch.long, device=device)
            empty_mat = torch.zeros((0, 2, 2), dtype=dtype, device=device)
            return empty_idx, empty_idx, empty_mat

        src_idx_tensor = torch.tensor(src_indices, dtype=torch.long, device=device)
        dst_idx_tensor = torch.tensor(dst_indices, dtype=torch.long, device=device)
        trans_mat_tensor = torch.stack(trans_mats, dim=0).to(device=device, dtype=dtype)
        return src_idx_tensor, dst_idx_tensor, trans_mat_tensor

    def _compute_span_evidence(self, role_states, context_output, context_mask):
        if role_states.size(0) == 0:
            return torch.zeros((0, 2), device=context_output.device, dtype=context_output.dtype)

        start_query = role_states * self.w_prompt_start.unsqueeze(0)
        end_query = role_states * self.w_prompt_end.unsqueeze(0)
        start_logits = torch.matmul(start_query, context_output.transpose(0, 1))
        end_logits = torch.matmul(end_query, context_output.transpose(0, 1))

        valid_token_mask = torch.ones_like(start_logits, dtype=torch.bool)
        valid_token_mask[:, 0] = False
        if context_mask is not None:
            valid_token_mask = valid_token_mask & context_mask.bool().unsqueeze(0)

        start_valid = start_logits.masked_fill(~valid_token_mask, -1e4)
        end_valid = end_logits.masked_fill(~valid_token_mask, -1e4)

        span_scores = start_valid.unsqueeze(-1) + end_valid.unsqueeze(-2)
        seq_len = context_output.size(0)
        start_positions = torch.arange(seq_len, device=context_output.device)
        end_positions = torch.arange(seq_len, device=context_output.device)
        span_mask = end_positions.unsqueeze(0) >= start_positions.unsqueeze(1)
        span_mask = span_mask.unsqueeze(0).expand(role_states.size(0), -1, -1)

        if self.config.max_span_length is not None and self.config.max_span_length > 0:
            max_span_mask = (end_positions.unsqueeze(0) - start_positions.unsqueeze(1)) < self.config.max_span_length
            span_mask = span_mask & max_span_mask.unsqueeze(0)

        if context_mask is not None:
            doc_mask = context_mask.bool()
            span_mask = span_mask & doc_mask.unsqueeze(0).unsqueeze(-1) & doc_mask.unsqueeze(0).unsqueeze(1)

        span_mask[:, 0, :] = False
        span_mask[:, :, 0] = False
        span_scores = span_scores.masked_fill(~span_mask, -1e4)

        z_entity = torch.max(span_scores.reshape(role_states.size(0), -1), dim=-1).values
        z_null = start_logits[:, 0] + end_logits[:, 0]
        delta = z_entity - z_null
        return torch.stack((delta, -delta), dim=-1)

    def _run_dual_stream_event(self, context_output, context_mask, role_anchors, roles, event_type):
        num_roles = len(roles)
        device = context_output.device
        dtype = context_output.dtype
        if num_roles == 0:
            empty_h = torch.zeros((0, self.config.d_model), device=device, dtype=dtype)
            empty_s = torch.zeros((0, 2), device=device, dtype=dtype)
            return {
                "role_states": [empty_h],
                "logic_states": [empty_s],
                "logic_probs": [empty_s],
                "p_pos_traj": [],
                "graph_norm_traj": [],
            }

        h_state = role_anchors
        prior_logits = self._get_event_role_prior_tensor(event_type, roles, device=device, dtype=dtype)

        activation = torch.matmul(role_anchors, context_output.transpose(0, 1)) / (self.config.d_model ** 0.5)
        if context_mask is not None:
            invalid_doc_mask = ~context_mask.bool()
            if torch.any(invalid_doc_mask):
                activation = activation.masked_fill(invalid_doc_mask.unsqueeze(0), -1e4)
        v_i = torch.max(activation, dim=1).values
        v_i = torch.tanh(v_i)

        s_state = torch.zeros((num_roles, 2), device=device, dtype=dtype)
        s_state[:, 0] = self.alpha * prior_logits[:, 0] + self.gamma * v_i
        s_state[:, 1] = self.alpha * prior_logits[:, 1] - self.gamma * v_i

        p_pos_traj = []
        graph_norm_traj = []
        role_states_per_round = []
        logic_states_per_round = []
        logic_probs_per_round = []
        src_idx, dst_idx, trans_mats = self._collect_active_edge_tensors(event_type, roles, device, dtype)

        for round_idx in range(self.iter_rounds):
            logic_prob = torch.softmax(s_state / self.logic_temperature, dim=-1)
            query = role_anchors + logic_prob[:, 0:1] * h_state

            semantic_msg = torch.zeros_like(h_state)
            graph_msg = torch.zeros((num_roles, 2), device=device, dtype=dtype)
            if src_idx.numel() > 0:
                source_h = h_state.index_select(0, src_idx)
                projected_source_h = torch.matmul(source_h, self.W_val)
                gate = torch.sigmoid(trans_mats[:, 0, 0])
                edge_weight = gate * logic_prob.index_select(0, src_idx)[:, 0]
                edge_semantic = edge_weight.unsqueeze(-1) * projected_source_h
                semantic_msg.index_add_(0, dst_idx, edge_semantic)

                source_logic = logic_prob.index_select(0, src_idx)
                edge_prob = torch.bmm(source_logic.unsqueeze(1), trans_mats).squeeze(1)
                edge_prob = torch.clamp(edge_prob, min=self.logic_eps, max=1.0 - self.logic_eps)
                edge_logit_msg = torch.log(edge_prob / (1.0 - edge_prob))
                graph_msg.index_add_(0, dst_idx, edge_logit_msg)
                graph_norm_traj.append(torch.norm(graph_msg.detach(), p=2).item())
            else:
                graph_norm_traj.append(0.0)

            e_in = query + self.beta * semantic_msg

            hidden_states = e_in.unsqueeze(0)
            encoder_hidden_states = context_output.unsqueeze(0)

            cross_mask = None
            if context_mask is not None:
                cross_mask = context_mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)
                cross_mask = cross_mask.expand(1, 1, num_roles, -1)
                cross_mask = (1.0 - cross_mask.to(dtype)) * -1e4

            if self.spatial_modulation:
                A_hat = torch.sigmoid(activation)
                B_i = logic_prob[:, 0:1] * A_hat
                if B_i.size(1) > 0:
                    B_i[:, 0] = 0.0
                bias = B_i.unsqueeze(0).unsqueeze(0).to(dtype=dtype)
                if cross_mask is None:
                    cross_mask = bias
                else:
                    cross_mask = cross_mask + bias

            layer = self.iter_decoder[round_idx]

            layer_outputs = layer(
                hidden_states,
                attention_mask=None,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=cross_mask,
            )
            h_state = layer_outputs[0].squeeze(0)

            span_msg = self._compute_span_evidence(h_state, context_output, context_mask)

            lambda_1_t, lambda_2_t = self._get_evidence_weights(round_idx, self.iter_rounds)
            s_state = self.logic_state_decay * s_state + lambda_1_t * graph_msg + lambda_2_t * span_msg

            post_logic_prob = torch.softmax(s_state / self.logic_temperature, dim=-1)
            role_states_per_round.append(h_state.clone())
            logic_states_per_round.append(s_state.clone())
            logic_probs_per_round.append(post_logic_prob.clone())
            p_pos_traj.append(torch.mean(post_logic_prob[:, 0]).detach().item())

        return {
            "role_states": role_states_per_round,
            "logic_states": logic_states_per_round,
            "logic_probs": logic_probs_per_round,
            "p_pos_traj": p_pos_traj,
            "graph_norm_traj": graph_norm_traj,
        }

    def _get_round_weights(self, num_rounds, device, dtype):
        if num_rounds <= 0:
            return torch.zeros((0,), device=device, dtype=dtype)
        if self.round_weighting == "uniform":
            weights = torch.ones((num_rounds,), device=device, dtype=dtype)
        else:
            weights = torch.arange(1, num_rounds + 1, device=device, dtype=dtype) / float(num_rounds)
        return weights / torch.clamp(weights.sum(), min=self.logic_eps)

    def _get_evidence_weights(self, round_idx, num_rounds):
        if num_rounds <= 0:
            return self.lambda_max * 0.0, self.lambda_max * 0.0

        progress = float(round_idx + 1) / float(num_rounds)
        if self.evidence_schedule == "linear":
            return self.lambda_max * (1.0 - progress), self.lambda_max * progress

        if self.evidence_schedule == "cosine":
            return (
                self.lambda_max * math.cos(progress * math.pi / 2.0),
                self.lambda_max * math.sin(progress * math.pi / 2.0),
            )

        return (
            self.lambda_max * self.evidence_mix,
            self.lambda_max * (1.0 - self.evidence_mix),
        )

    def _get_decode_round_index(self, num_rounds):
        if num_rounds <= 1:
            return 0
        decode_round = self.decode_round.lower()
        if decode_round == "last":
            return num_rounds - 1
        if decode_round == "first":
            return 0
        try:
            round_idx = int(decode_round) - 1
        except ValueError:
            return num_rounds - 1
        return min(max(round_idx, 0), num_rounds - 1)

    def _build_logic_targets(self, roles, target_info, device):
        labels = []
        for role in roles:
            target = target_info.get(role, {"span_s": [], "span_e": []}) if target_info is not None else {"span_s": [], "span_e": []}
            has_positive = any((span_s != 0 or span_e != 0) for span_s, span_e in zip(target.get("span_s", []), target.get("span_e", [])))
            labels.append(0 if has_positive else 1)
        if labels:
            return torch.tensor(labels, dtype=torch.long, device=device)
        return torch.zeros((0,), dtype=torch.long, device=device)

    def _make_forced_null_logits(self, template_logits):
        forced_logits = torch.full_like(template_logits, -1e4)
        forced_logits[0] = 0.0
        return forced_logits

    def forward(
        self,
        enc_input_ids=None,
        enc_mask_ids=None,
        dec_prompt_ids=None,
        dec_prompt_mask_ids=None,
        arg_joint_prompts=None,
        target_info=None,
        old_tok_to_new_tok_indexs=None,
        arg_list=None,
        event_types=None,
    ):
        if self.config.context_representation == 'decoder':
            context_outputs = self.model(
                enc_input_ids,
                attention_mask=enc_mask_ids,
                return_dict=True,
            )
            decoder_context = context_outputs.encoder_last_hidden_state
            context_outputs = context_outputs.last_hidden_state
        else:
            context_outputs = self.model.encoder(
                enc_input_ids,
                attention_mask=enc_mask_ids,
            )
            context_outputs = context_outputs.last_hidden_state
            decoder_context = context_outputs

        decoder_prompt_outputs = self.model.decoder(
            input_ids=dec_prompt_ids,
            attention_mask=dec_prompt_mask_ids,
            encoder_hidden_states=decoder_context,
            encoder_attention_mask=enc_mask_ids,
        )
        decoder_prompt_outputs = decoder_prompt_outputs.last_hidden_state

        self._log_runtime_graph_sparsity(event_types, [list(ajp.keys()) for ajp in arg_joint_prompts] if arg_joint_prompts else None)

        if (not self.training) and (not self._feature3_infer_logged):
            logger.info(
                "Feature3 inference policy: decode_round=%s role_presence_threshold=%s",
                self.decode_round,
                self.role_presence_threshold,
            )
            self._feature3_infer_logged = True

        logit_lists = list()

        total_span_loss = torch.tensor(0.0, device=self.config.device)
        total_logic_loss = torch.tensor(0.0, device=self.config.device)
        total_span_terms = 0
        total_logic_terms = 0
        span_round_loss_sums = [torch.tensor(0.0, device=self.config.device) for _ in range(self.iter_rounds)]
        logic_round_loss_sums = [torch.tensor(0.0, device=self.config.device) for _ in range(self.iter_rounds)]

        for i, (context_output, decoder_prompt_output, arg_joint_prompt, old_tok_to_new_tok_index) in \
            enumerate(zip(context_outputs, decoder_prompt_outputs, arg_joint_prompts, old_tok_to_new_tok_indexs)):

            roles = list(arg_joint_prompt.keys())
            event_type = event_types[i] if event_types is not None and i < len(event_types) else ""

            round_role_states = None
            selected_role_states = None
            selected_logic_probs = None
            round_logic_states = None

            if self.dual_stream:
                role_anchors = self._extract_role_anchors(decoder_prompt_output, arg_joint_prompt, roles)
                context_mask = enc_mask_ids[i]

                round_outputs = self._run_dual_stream_event(
                    context_output=context_output,
                    context_mask=context_mask,
                    role_anchors=role_anchors,
                    roles=roles,
                    event_type=event_type,
                )
                round_role_states = round_outputs["role_states"]
                round_logic_states = round_outputs["logic_states"]
                logic_probs = round_outputs["logic_probs"]

                decode_round_idx = self._get_decode_round_index(len(round_role_states))
                if round_role_states:
                    selected_role_states = round_role_states[decode_round_idx]
                if logic_probs:
                    selected_logic_probs = logic_probs[decode_round_idx]

                if self.training:
                    round_weights = self._get_round_weights(len(round_role_states), context_output.device, context_output.dtype)
                    if round_logic_states:
                        target = target_info[i] if target_info else {}
                        logic_targets = self._build_logic_targets(roles, target, context_output.device)
                        if logic_targets.numel() > 0:
                            for round_idx, round_logic_state in enumerate(round_logic_states):
                                round_logic_loss = self.loss_fct(round_logic_state / self.logic_temperature, logic_targets)
                                weighted_logic_loss = round_weights[round_idx] * round_logic_loss
                                total_logic_loss = total_logic_loss + weighted_logic_loss
                                logic_round_loss_sums[round_idx] = logic_round_loss_sums[round_idx] + weighted_logic_loss.detach()
                            total_logic_terms += len(roles)

            output = dict()
            for role_idx, arg_role in enumerate(roles):
                prompt_slots = arg_joint_prompt[arg_role]

                role_state = None
                if selected_role_states is not None:
                    role_state = selected_role_states[role_idx]

                start_logits_list, end_logits_list = self._compute_logits_for_role(
                    context_output, prompt_slots, decoder_prompt_output, role_state
                )

                if (not self.training) and self.role_presence_threshold >= 0.0 and selected_logic_probs is not None:
                    if selected_logic_probs[role_idx, 0].item() < self.role_presence_threshold:
                        start_logits_list = [self._make_forced_null_logits(sl) for sl in start_logits_list]
                        end_logits_list = [self._make_forced_null_logits(el) for el in end_logits_list]

                output[arg_role] = [start_logits_list, end_logits_list]

                if self.training:
                    target = target_info[i][arg_role]

                    if self.dual_stream and round_role_states:
                        role_span_cnt_accumulated = False
                        for round_idx, r_states in enumerate(round_role_states):
                            r_state = r_states[role_idx]
                            r_start_logits, r_end_logits = self._compute_logits_for_role(
                                context_output, prompt_slots, decoder_prompt_output, r_state
                            )
                            role_span_loss, role_span_cnt = self._compute_single_role_loss(
                                r_start_logits, r_end_logits, target, old_tok_to_new_tok_index
                            )
                            if role_span_cnt > 0:
                                weighted_span_loss = round_weights[round_idx] * role_span_loss
                                total_span_loss = total_span_loss + weighted_span_loss
                                span_round_loss_sums[round_idx] = span_round_loss_sums[round_idx] + weighted_span_loss.detach()
                                if not role_span_cnt_accumulated:
                                    total_span_terms += role_span_cnt
                                    role_span_cnt_accumulated = True
                    else:
                        role_span_loss, role_span_cnt = self._compute_single_role_loss(
                            start_logits_list, end_logits_list, target, old_tok_to_new_tok_index
                        )
                        total_span_loss = total_span_loss + role_span_loss
                        total_span_terms += role_span_cnt

            logit_lists.append(output)

        if self.training:
            normalized_span_loss = total_span_loss / max(total_span_terms, 1)
            if total_logic_terms > 0:
                normalized_logic_loss = total_logic_loss / total_logic_terms
            else:
                normalized_logic_loss = torch.tensor(0.0, device=self.config.device)

            final_loss = self.span_loss_weight * normalized_span_loss + self.logic_loss_weight * normalized_logic_loss

            self.latest_loss_stats = {
                "loss_total": float(final_loss.detach().item()),
                "loss_span": float(normalized_span_loss.detach().item()),
                "loss_logic": float(normalized_logic_loss.detach().item()),
                "span_round_losses": [float(x.item()) for x in span_round_loss_sums],
                "logic_round_losses": [float(x.item()) for x in logic_round_loss_sums],
            }
            return final_loss, logit_lists

        self.latest_loss_stats = {}
        return [], logit_lists

    def _compute_logits_for_role(self, context_output, prompt_slots, decoder_prompt_output, role_state):
        start_logits_list = list()
        end_logits_list = list()
        for (p_start, p_end) in zip(prompt_slots['tok_s'], prompt_slots['tok_e']):
            prompt_query_sub = decoder_prompt_output[p_start:p_end]
            prompt_query_sub = torch.mean(prompt_query_sub, dim=0).unsqueeze(0)

            if role_state is not None:
                prompt_query_sub = (prompt_query_sub + role_state.unsqueeze(0)) / 2.0

            start_query = (prompt_query_sub * self.w_prompt_start).unsqueeze(-1)
            end_query = (prompt_query_sub * self.w_prompt_end).unsqueeze(-1)

            start_logits = torch.bmm(context_output.unsqueeze(0), start_query).squeeze()
            end_logits = torch.bmm(context_output.unsqueeze(0), end_query).squeeze()

            start_logits_list.append(start_logits)
            end_logits_list.append(end_logits)
        return start_logits_list, end_logits_list

    def _compute_single_role_loss(self, start_logits_list, end_logits_list, target, old_tok_to_new_tok_index):
        predicted_spans = list()
        for (start_logits, end_logits) in zip(start_logits_list, end_logits_list):
            if self.config.matching_method_train == 'accurate':
                predicted_spans.append(get_best_span(start_logits, end_logits, old_tok_to_new_tok_index, self.config.max_span_length))
            elif self.config.matching_method_train == 'max':
                predicted_spans.append(get_best_span_simple(start_logits, end_logits))
            else:
                raise AssertionError()

        target_span_s = list(target["span_s"])
        target_span_e = list(target["span_e"])

        target_spans = [[s, e] for (s, e) in zip(target_span_s, target_span_e)]
        if len(target_spans) < len(predicted_spans):
            pad_len = len(predicted_spans) - len(target_spans)
            target_spans = target_spans + [[0, 0]] * pad_len
            target_span_s = target_span_s + [0] * pad_len
            target_span_e = target_span_e + [0] * pad_len

        if self.config.bipartite:
            idx_preds, idx_targets = hungarian_matcher(predicted_spans, target_spans)
        else:
            idx_preds = list(range(len(predicted_spans)))
            idx_targets = list(range(len(target_spans)))
            if len(idx_targets) > len(idx_preds):
                idx_targets = idx_targets[0:len(idx_preds)]
            idx_preds = torch.as_tensor(idx_preds, dtype=torch.int64)
            idx_targets = torch.as_tensor(idx_targets, dtype=torch.int64)

        cnt = len(idx_preds)
        if cnt == 0:
            return torch.tensor(0.0, device=self.config.device), 0

        start_targets = torch.as_tensor(target_span_s, dtype=torch.long, device=self.config.device)[idx_targets]
        end_targets = torch.as_tensor(target_span_e, dtype=torch.long, device=self.config.device)[idx_targets]
        start_loss = self.loss_fct(torch.stack(start_logits_list)[idx_preds], start_targets)
        end_loss = self.loss_fct(torch.stack(end_logits_list)[idx_preds], end_targets)
        return (start_loss + end_loss) / 2, cnt
