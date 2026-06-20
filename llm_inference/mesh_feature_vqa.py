import argparse
import copy
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def add_llava_repo_to_path(llava_repo: str) -> None:
    repo = Path(llava_repo).expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"LLaVA repo not found: {repo}")
    sys.path.insert(0, str(repo))


def load_pca_model(path: str):
    import joblib

    return joblib.load(Path(path).expanduser())


def inverse_transform_pca(features: np.ndarray, pca, batch_size: int) -> np.ndarray:
    chunks = []
    for start in range(0, features.shape[0], batch_size):
        end = min(start + batch_size, features.shape[0])
        chunks.append(pca.inverse_transform(features[start:end].astype(np.float32)))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def load_feature_norms(path: str, valid: np.ndarray | None) -> np.ndarray:
    norms = load_feature_norm_array(path)
    if valid is not None:
        if norms.shape[0] != valid.shape[0]:
            raise ValueError(
                "Feature norm count does not match mesh feature vertex count before "
                f"filtering: norms={norms.shape[0]}, features={valid.shape[0]}"
            )
        norms = norms[valid]

    if not np.isfinite(norms).all():
        raise ValueError("Mesh feature norms contain non-finite values.")
    return norms.astype(np.float32)


def load_feature_norm_array(path: str, mmap_mode: str | None = None) -> np.ndarray:
    norms = np.load(Path(path).expanduser(), mmap_mode=mmap_mode)
    if norms.ndim == 2 and norms.shape[1] == 1:
        norms = norms[:, 0]
    elif norms.ndim != 1:
        raise ValueError(
            f"Expected mesh feature norms with shape [V] or [V,1], got {norms.shape}"
        )
    return norms


def restore_feature_magnitudes(attrs: np.ndarray, norms: np.ndarray) -> np.ndarray:
    decoded_norms = np.linalg.norm(attrs, axis=1, keepdims=True)
    attrs = attrs / np.clip(decoded_norms, 1e-6, None)
    return attrs * norms[:, None]


def compute_entropy_numpy(features: np.ndarray, batch_size: int) -> np.ndarray:
    tensor = torch.from_numpy(features)
    return compute_entropy(tensor, batch_size).numpy()


def compute_entropy(features: torch.Tensor, batch_size: int) -> torch.Tensor:
    entropies = []
    for start in range(0, features.shape[0], batch_size):
        end = min(start + batch_size, features.shape[0])
        probs = torch.softmax(features[start:end].float(), dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        entropies.append(entropy.cpu())
    return torch.cat(entropies, dim=0)


def load_mesh_features(args) -> torch.Tensor:
    attrs = np.load(Path(args.mesh_feature_path).expanduser())
    if attrs.ndim != 2:
        raise ValueError(f"Expected mesh features with shape [V, C], got {attrs.shape}")

    valid = np.isfinite(attrs).all(axis=1)
    if not valid.any():
        raise ValueError("No finite mesh feature rows found.")
    if valid.sum() != len(valid):
        print(f"[mesh] Dropping {len(valid) - int(valid.sum())} invalid vertices.")
        attrs = attrs[valid]

    if args.pca_model_path:
        pca = load_pca_model(args.pca_model_path)
        attrs = inverse_transform_pca(attrs, pca, args.decode_batch_size)
        print(f"[mesh] PCA decoded features: {attrs.shape}")
    else:
        attrs = attrs.astype(np.float32)
        print(f"[mesh] Loaded raw features: {attrs.shape}")

    if args.mesh_feature_norm_path:
        norms = load_feature_norms(args.mesh_feature_norm_path, valid)
        keep_norm = norms > args.min_feature_norm
        if not keep_norm.any():
            raise ValueError(
                "No vertices remain after applying --min_feature_norm="
                f"{args.min_feature_norm}."
            )
        if keep_norm.sum() != len(keep_norm):
            print(
                "[mesh] Dropping "
                f"{len(keep_norm) - int(keep_norm.sum())} vertices with feature norm "
                f"<= {args.min_feature_norm}."
            )
            attrs = attrs[keep_norm]
            norms = norms[keep_norm]
        attrs = restore_feature_magnitudes(attrs, norms)
        restored_norms = np.linalg.norm(attrs, axis=1)
        print(
            "[mesh] Restored feature magnitudes from norm mesh: "
            f"norms={norms.shape}, restored mean={restored_norms.mean():.4f}, "
            f"min={restored_norms.min():.4f}, max={restored_norms.max():.4f}"
        )

    features = torch.from_numpy(attrs)
    if args.normalize:
        features = F.normalize(features, p=2, dim=-1, eps=1e-6)
    return features


def stream_decode_mesh_features_to_pseudo_patches(args) -> torch.Tensor:
    if not args.pca_model_path:
        raise ValueError("Streaming decode requires --pca_model_path.")

    attrs = np.load(Path(args.mesh_feature_path).expanduser(), mmap_mode="r")
    if attrs.ndim != 2:
        raise ValueError(f"Expected mesh features with shape [V, C], got {attrs.shape}")

    pca = load_pca_model(args.pca_model_path)
    norms = None
    if args.mesh_feature_norm_path:
        norms = load_feature_norm_array(args.mesh_feature_norm_path, mmap_mode="r")
        if norms.shape[0] != attrs.shape[0]:
            raise ValueError(
                "Feature norm count does not match mesh feature vertex count: "
                f"norms={norms.shape[0]}, features={attrs.shape[0]}"
            )

    patch_tokens = args.patch_size * args.patch_size
    num_select = args.num_blocks * patch_tokens
    best_entropy = np.empty((0,), dtype=np.float32)
    best_features = np.empty((0, pca.n_features_in_), dtype=np.float32)
    kept_vertices = 0
    dropped_invalid = 0
    dropped_norm = 0

    print(
        "[mesh] Streaming PCA decode/top-k selection: "
        f"vertices={attrs.shape[0]}, compressed_dim={attrs.shape[1]}, "
        f"decoded_dim={pca.n_features_in_}, chunk={args.decode_batch_size}, "
        f"target_vertices={num_select}"
    )

    for start in range(0, attrs.shape[0], args.decode_batch_size):
        end = min(start + args.decode_batch_size, attrs.shape[0])
        compressed = np.asarray(attrs[start:end]).astype(np.float32)
        finite = np.isfinite(compressed).all(axis=1)

        chunk_norms = None
        if norms is not None:
            chunk_norms = np.asarray(norms[start:end]).astype(np.float32)
            finite &= np.isfinite(chunk_norms)
            keep_norm = chunk_norms > args.min_feature_norm
            dropped_norm += int((finite & ~keep_norm).sum())
            valid = finite & keep_norm
        else:
            valid = finite

        dropped_invalid += int((~finite).sum())

        if not valid.any():
            continue

        if valid.sum() != len(valid):
            compressed = compressed[valid]
            if chunk_norms is not None:
                chunk_norms = chunk_norms[valid]

        decoded = pca.inverse_transform(compressed).astype(np.float32)
        if chunk_norms is not None:
            decoded = restore_feature_magnitudes(decoded, chunk_norms)
        if args.normalize:
            decoded = F.normalize(torch.from_numpy(decoded), p=2, dim=-1, eps=1e-6).numpy()

        entropy = compute_entropy_numpy(decoded, args.entropy_batch_size)
        kept_vertices += decoded.shape[0]

        if best_features.size:
            combined_entropy = np.concatenate([best_entropy, entropy], axis=0)
            combined_features = np.concatenate([best_features, decoded], axis=0)
        else:
            combined_entropy = entropy
            combined_features = decoded

        k = min(num_select, combined_entropy.shape[0])
        if k < combined_entropy.shape[0]:
            idx = np.argpartition(combined_entropy, -k)[-k:]
            order = np.argsort(combined_entropy[idx])[::-1]
            idx = idx[order]
        else:
            idx = np.argsort(combined_entropy)[::-1]

        best_entropy = combined_entropy[idx].astype(np.float32, copy=True)
        best_features = combined_features[idx].astype(np.float32, copy=True)

    if best_features.shape[0] < patch_tokens:
        raise ValueError(
            f"Need at least {patch_tokens} valid vertices for one pseudo patch block; "
            f"got {best_features.shape[0]} after streaming decode."
        )

    num_blocks = min(args.num_blocks, best_features.shape[0] // patch_tokens)
    selected = best_features[: num_blocks * patch_tokens]
    blocks = selected.reshape(num_blocks, args.patch_size, args.patch_size, selected.shape[-1])
    blocks = torch.from_numpy(blocks).permute(0, 3, 1, 2).contiguous()

    if norms is not None and selected.size:
        selected_norms = np.linalg.norm(selected, axis=1)
        print(
            "[mesh] Restored selected feature norms: "
            f"mean={selected_norms.mean():.4f}, min={selected_norms.min():.4f}, "
            f"max={selected_norms.max():.4f}"
        )
    print(
        "[mesh] Streaming selection complete: "
        f"kept_vertices={kept_vertices}, dropped_invalid={dropped_invalid}, "
        f"dropped_low_norm={dropped_norm}, selected={selected.shape[0]} "
        f"as {num_blocks} blocks: {tuple(blocks.shape)}"
    )
    return blocks


def mesh_features_to_pseudo_patches(features: torch.Tensor, args) -> torch.Tensor:
    patch_tokens = args.patch_size * args.patch_size
    max_blocks = features.shape[0] // patch_tokens
    num_blocks = min(args.num_blocks, max_blocks)
    if num_blocks <= 0:
        raise ValueError(
            f"Need at least {patch_tokens} valid vertices for one pseudo patch block; "
            f"got {features.shape[0]}."
        )

    num_select = num_blocks * patch_tokens
    entropy = compute_entropy(features, args.entropy_batch_size)
    topk = torch.topk(entropy, k=num_select, largest=True, sorted=True).indices
    selected = features[topk]

    blocks = selected.reshape(num_blocks, args.patch_size, args.patch_size, features.shape[-1])
    blocks = blocks.permute(0, 3, 1, 2).contiguous()
    print(
        f"[mesh] Selected {num_select} vertices as {num_blocks} blocks: "
        f"{tuple(blocks.shape)}"
    )
    return blocks


def project_feature_blocks_if_needed(
    model,
    feature_blocks: torch.Tensor,
    hidden_size: int,
    args,
) -> torch.Tensor:
    feature_dim = feature_blocks.shape[1]
    if feature_dim == hidden_size:
        print("[mesh] Feature blocks already match LLM hidden size.")
        return feature_blocks

    if args.feature_space == "projected":
        raise ValueError(
            "Feature dimension does not match LLM hidden size, but --feature_space=projected "
            f"was specified. feature_dim={feature_dim}, hidden_size={hidden_size}."
        )

    projector = getattr(model.get_model(), "mm_projector", None)
    if projector is None:
        raise ValueError(
            "Decoded mesh features do not match LLM hidden size and the loaded model "
            "does not expose mm_projector for vision-feature projection."
        )

    if args.feature_space == "auto":
        print(
            "[mesh] Feature dim differs from hidden size; treating decoded features as "
            "pre-projector vision features and applying model.mm_projector."
        )
    elif args.feature_space != "vision":
        raise ValueError(f"Unknown feature_space: {args.feature_space}")

    b, c, h, w = feature_blocks.shape
    tokens = feature_blocks.permute(0, 2, 3, 1).reshape(b, h * w, c)
    projected = []
    device = args.input_device
    dtype = torch.float16
    projector = projector.to(device=device, dtype=dtype)
    projector.eval()

    with torch.inference_mode():
        for start in range(0, tokens.shape[0], args.project_batch_size):
            end = min(start + args.project_batch_size, tokens.shape[0])
            chunk = tokens[start:end].to(device=device, dtype=dtype)
            out = projector(chunk).detach().cpu().float()
            projected.append(out)

    projected_tokens = torch.cat(projected, dim=0)
    if projected_tokens.shape[-1] != hidden_size:
        raise ValueError(
            "Projected feature dimension still does not match hidden size. "
            f"projected_dim={projected_tokens.shape[-1]}, hidden_size={hidden_size}. "
            "The mesh features were likely extracted from a different LLaVA checkpoint."
        )

    projected_blocks = projected_tokens.reshape(b, h, w, hidden_size).permute(0, 3, 1, 2)
    print(f"[mesh] Projected feature blocks: {tuple(projected_blocks.shape)}")
    return projected_blocks.contiguous()


def init_llava(args):
    add_llava_repo_to_path(args.llava_repo)

    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import get_model_name_from_path

    model_base = args.model_base
    model_path = args.model_path
    if not model_base:
        model_base = None
    if not model_path:
        model_path = model_base
        model_base = None

    model_name = args.model_name_override or get_model_name_from_path(model_path)
    print(f"[llava] Loading model: {model_name}")
    tokenizer, model, _, context_len = load_pretrained_model(
        model_path,
        model_base,
        model_name,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )
    model.eval()
    model.tie_weights()
    model.config.splattalk_keep_logits_dtype = True
    patch_splattalk_qwen_logits_to_keep(model)
    return tokenizer, model, model_name, context_len


def patch_splattalk_qwen_logits_to_keep(model) -> None:
    if not model.__class__.__name__.lower().startswith("llavaqwen"):
        return

    original_forward = model.forward

    def forward_with_logits_to_keep(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        position_ids: torch.LongTensor = None,
        past_key_values=None,
        inputs_embeds: torch.FloatTensor = None,
        labels: torch.LongTensor = None,
        use_cache: bool = None,
        output_attentions: bool = None,
        output_hidden_states: bool = None,
        images: torch.FloatTensor = None,
        image_sizes=None,
        return_dict: bool = None,
        modalities=None,
        dpo_forward: bool = False,
        cache_position=None,
        training: bool = True,
        logits_to_keep=0,
        **kwargs,
    ):
        if inputs_embeds is None or labels is not None:
            return original_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                images=images,
                image_sizes=image_sizes,
                return_dict=return_dict,
                modalities=modalities or ["image"],
                dpo_forward=dpo_forward,
                cache_position=cache_position,
                training=training,
            )

        from transformers.modeling_outputs import CausalLMOutputWithPast

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        if logits_to_keep and logits_to_keep > 0:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden_states)
        if not getattr(self.config, "splattalk_keep_logits_dtype", False):
            logits = logits.float()

        if not return_dict:
            return (logits,) + outputs[1:]

        return CausalLMOutputWithPast(
            loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    model.forward = types.MethodType(forward_with_logits_to_keep, model)


def init_hf_llava(args):
    from transformers import AutoConfig, AutoTokenizer, LlavaOnevisionForConditionalGeneration

    model_path = args.model_path or args.model_base
    print(f"[hf] Loading model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map=args.device_map,
    )
    model.eval()
    cfg = AutoConfig.from_pretrained(model_path)
    context_len = getattr(cfg.text_config, "max_position_embeddings", 32768)
    return tokenizer, model, model_path, context_len


def resolve_backend(args) -> str:
    if args.backend != "auto":
        return args.backend

    model_path = args.model_path or args.model_base
    if "llava-hf/" in model_path or "llava_onevision" in model_path or model_path.endswith("-hf"):
        return "hf"

    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_path)
        if getattr(cfg, "model_type", None) == "llava_onevision":
            return "hf"
    except Exception:
        pass

    return "splattalk"


def get_hidden_size(model) -> int:
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "hidden_size"):
        return int(model.config.text_config.hidden_size)
    if hasattr(model.config, "hidden_size"):
        return int(model.config.hidden_size)
    if hasattr(model.get_model().config, "hidden_size"):
        return int(model.get_model().config.hidden_size)
    raise AttributeError("Cannot determine model hidden_size.")


def build_input_ids(question: str, num_blocks: int, tokenizer, model_name: str):
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import SeparatorStyle, conv_templates
    from llava.mm_utils import tokenizer_image_token

    conv_mode = args_conv_mode(model_name)
    conv = copy.deepcopy(conv_templates[conv_mode])
    prompt = (DEFAULT_IMAGE_TOKEN * num_blocks) + "\n" + question
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)

    input_ids = tokenizer_image_token(
        conv.get_prompt(),
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0)
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    return input_ids, stop_str


def args_conv_mode(model_name: str) -> str:
    # The SplatTalk-LLaVA-Inference code path uses Qwen chat templates.
    return "qwen_1_5"


def generate_answer(model, tokenizer, model_name: str, feature_blocks: torch.Tensor, question: str, args) -> str:
    input_ids, stop_str = build_input_ids(question, feature_blocks.shape[0], tokenizer, model_name)
    input_ids = input_ids.to(args.input_device)
    feature_blocks = feature_blocks.to(device=args.input_device, dtype=torch.float16)

    with torch.inference_mode():
        from llava.model.llava_arch import LlavaMetaForCausalLM

        position_ids = None
        attention_mask = None
        (_, position_ids, attention_mask, _, inputs_embeds, _) = (
            LlavaMetaForCausalLM.prepare_inputs_labels_for_multimodal_image_features(
                model,
                input_ids,
                position_ids,
                attention_mask,
                None,
                None,
                feature_blocks,
                image_sizes=[args.image_height, args.image_width],
            )
        )
        output_ids = super(type(model), model).generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            do_sample=args.do_sample,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            logits_to_keep=1,
            use_cache=False,
        )

    text = tokenizer.decode(output_ids[0]).strip()
    if stop_str and text.endswith(stop_str):
        text = text[: -len(stop_str)].strip()
    return text


def build_hf_input_embeds(model, tokenizer, feature_blocks: torch.Tensor, question: str, args):
    image_token = "<image>"
    prompt = (image_token * feature_blocks.shape[0]) + "\n" + question

    if getattr(tokenizer, "chat_template", None):
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            pass

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    image_token_id = getattr(model.config, "image_token_index", tokenizer.convert_tokens_to_ids(image_token))
    input_ids = input_ids.to(args.input_device)

    embed_layer = model.get_input_embeddings()
    text_embeds = embed_layer(input_ids).squeeze(0)
    feature_tokens = feature_blocks.permute(0, 2, 3, 1).reshape(
        feature_blocks.shape[0],
        args.patch_size * args.patch_size,
        feature_blocks.shape[1],
    )

    pieces = []
    feature_idx = 0
    ids = input_ids.squeeze(0)
    for token_idx, token_id in enumerate(ids):
        if int(token_id) == int(image_token_id):
            if feature_idx >= feature_tokens.shape[0]:
                raise ValueError("Prompt contains more <image> tokens than feature blocks.")
            pieces.append(feature_tokens[feature_idx].to(device=args.input_device, dtype=text_embeds.dtype))
            feature_idx += 1
        else:
            pieces.append(text_embeds[token_idx : token_idx + 1])

    if feature_idx != feature_tokens.shape[0]:
        raise ValueError(
            f"Prompt consumed {feature_idx} feature blocks but {feature_tokens.shape[0]} were provided."
        )

    inputs_embeds = torch.cat(pieces, dim=0).unsqueeze(0)
    attention_mask = torch.ones(
        inputs_embeds.shape[:2],
        dtype=torch.long,
        device=inputs_embeds.device,
    )
    return inputs_embeds, attention_mask


def generate_answer_hf(model, tokenizer, feature_blocks: torch.Tensor, question: str, args) -> str:
    feature_blocks = feature_blocks.to(device=args.input_device, dtype=torch.float16)
    inputs_embeds, attention_mask = build_hf_input_embeds(model, tokenizer, feature_blocks, question, args)

    with torch.inference_mode():
        output_ids = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            do_sample=args.do_sample,
            temperature=args.temperature if args.do_sample else None,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def run_single_question(args, tokenizer, model, model_name, feature_blocks):
    if args.backend_resolved == "hf":
        answer = generate_answer_hf(model, tokenizer, feature_blocks, args.question, args)
    else:
        answer = generate_answer(model, tokenizer, model_name, feature_blocks, args.question, args)
    result = {
        "question": args.question,
        "answer": answer,
        "num_blocks": int(feature_blocks.shape[0]),
        "feature_shape": list(feature_blocks.shape),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output_json:
        Path(args.output_json).expanduser().parent.mkdir(parents=True, exist_ok=True)
        with open(Path(args.output_json).expanduser(), "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


def run_question_json(args, tokenizer, model, model_name, feature_blocks):
    with open(Path(args.question_json).expanduser(), "r") as f:
        data = json.load(f)

    rows = data
    if args.scene_id:
        rows = [row for row in data if row.get("scene_id") == args.scene_id]

    results = []
    gts = []
    for idx, row in enumerate(rows):
        question = row["question"]
        if args.mode == "sqa" and row.get("situation"):
            question = row["situation"] + " " + question

        if args.backend_resolved == "hf":
            answer = generate_answer_hf(model, tokenizer, feature_blocks, question, args)
        else:
            answer = generate_answer(model, tokenizer, model_name, feature_blocks, question, args)
        qid = row.get("question_id", idx)
        results.append({"question_id": qid, "text": answer})
        if "answers" in row:
            gts.append({"question_id": qid, "text": row["answers"]})
        print(f"Q: {question}")
        print(f"A: {answer}")
        print("------------")

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.scene_id or "results"
    with open(output_dir / f"{stem}.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    if gts:
        with open(output_dir / f"{stem}_gt.json", "w") as f:
            json.dump(gts, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        "Run a SplatTalk-style entropy baseline over semantic mesh vertex features."
    )
    parser.add_argument("--mesh_feature_path", required=True)
    parser.add_argument(
        "--mesh_feature_norm_path",
        default="",
        help=(
            "Optional mesh-lifted per-vertex L2 norm path. Use this when the PCA "
            "features were fitted on L2-normalized dense features: after PCA decode, "
            "decoded directions are re-normalized and multiplied by these norms."
        ),
    )
    parser.add_argument("--min_feature_norm", type=float, default=1e-6)
    parser.add_argument("--pca_model_path", default=None)
    parser.add_argument("--llava_repo", default="~/Lingzhen/SplatTalk-LLaVA-Inference")
    parser.add_argument("--model_base", default="lmms-lab/llava-onevision-qwen2-7b-ov")
    parser.add_argument("--model_path", default="")
    parser.add_argument("--model_name_override", default=None)
    parser.add_argument("--backend", choices=["auto", "hf", "splattalk"], default="auto")
    parser.add_argument("--question", default="")
    parser.add_argument("--question_json", default="")
    parser.add_argument("--scene_id", default="")
    parser.add_argument("--mode", choices=["scanqa", "sqa"], default="scanqa")
    parser.add_argument("--output_json", default="")
    parser.add_argument("--output_dir", default="outputs/mesh_feature_vqa")
    parser.add_argument("--num_blocks", type=int, default=44)
    parser.add_argument("--patch_size", type=int, default=27)
    parser.add_argument("--decode_batch_size", type=int, default=50000)
    parser.add_argument("--entropy_batch_size", type=int, default=50000)
    parser.add_argument("--project_batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--image_height", type=int, default=365)
    parser.add_argument("--image_width", type=int, default=494)
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--input_device", default="cuda")
    parser.add_argument("--attn_implementation", default=None)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument(
        "--disable_stream_decode_topk",
        action="store_true",
        help=(
            "Disable memory-efficient PCA decode/top-k selection. By default, PCA "
            "mesh features are decoded in chunks and only selected pseudo-patch "
            "vertices are kept in memory."
        ),
    )
    parser.add_argument(
        "--feature_space",
        choices=["auto", "projected", "vision"],
        default="auto",
        help=(
            "Space of decoded mesh features. 'projected' means already in LLM hidden "
            "space; 'vision' means apply the loaded LLaVA mm_projector before generation."
        ),
    )
    parser.add_argument("--save_feature_blocks", default="")
    parser.add_argument(
        "--batch_scenes_json",
        default="",
        help=(
            "Path to a JSON file listing scenes to process in batch. Each entry is a "
            "dict with keys: scene_id, mesh_feature_path, mesh_feature_norm_path, "
            "pca_model_path, output_dir. The LLaVA model is loaded once and reused."
        ),
    )
    args = parser.parse_args()

    if args.batch_scenes_json:
        run_batch_scenes(args)
        return

    if not args.question and not args.question_json:
        parser.error("Provide either --question or --question_json.")

    run_single_scene(args)


def run_single_scene(args):
    args.backend_resolved = resolve_backend(args)
    print(f"[backend] Using {args.backend_resolved}")
    if args.backend_resolved == "hf":
        tokenizer, model, model_name, context_len = init_hf_llava(args)
    else:
        tokenizer, model, model_name, context_len = init_llava(args)
    if args.pca_model_path and not args.disable_stream_decode_topk:
        feature_blocks = stream_decode_mesh_features_to_pseudo_patches(args)
    else:
        features = load_mesh_features(args)
        feature_blocks = mesh_features_to_pseudo_patches(features, args)

    hidden_size = get_hidden_size(model)
    feature_blocks = project_feature_blocks_if_needed(model, feature_blocks, hidden_size, args)
    print(f"[llava] context_len={context_len}, hidden_size={hidden_size}")

    if args.save_feature_blocks:
        save_path = Path(args.save_feature_blocks).expanduser()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(feature_blocks.cpu(), save_path)
        print(f"[mesh] Saved feature blocks to {save_path}")

    if args.question_json:
        run_question_json(args, tokenizer, model, model_name, feature_blocks)
    else:
        run_single_question(args, tokenizer, model, model_name, feature_blocks)


def run_batch_scenes(args):
    import copy as _copy

    scenes = json.loads(Path(args.batch_scenes_json).expanduser().read_text())
    print(f"[batch] {len(scenes)} scenes to process")

    args.backend_resolved = resolve_backend(args)
    print(f"[backend] Using {args.backend_resolved}")
    if args.backend_resolved == "hf":
        tokenizer, model, model_name, context_len = init_hf_llava(args)
    else:
        tokenizer, model, model_name, context_len = init_llava(args)
    hidden_size = get_hidden_size(model)
    print(f"[llava] context_len={context_len}, hidden_size={hidden_size}")

    for idx, scene_cfg in enumerate(scenes):
        scene_id = scene_cfg["scene_id"]
        print(f"\n[batch {idx+1}/{len(scenes)}] {scene_id}")

        scene_args = _copy.copy(args)
        scene_args.mesh_feature_path = scene_cfg["mesh_feature_path"]
        scene_args.mesh_feature_norm_path = scene_cfg.get("mesh_feature_norm_path", "")
        scene_args.pca_model_path = scene_cfg.get("pca_model_path", args.pca_model_path)
        scene_args.scene_id = scene_id
        scene_args.output_dir = scene_cfg.get("output_dir", args.output_dir)

        try:
            if scene_args.pca_model_path and not scene_args.disable_stream_decode_topk:
                feature_blocks = stream_decode_mesh_features_to_pseudo_patches(scene_args)
            else:
                features = load_mesh_features(scene_args)
                feature_blocks = mesh_features_to_pseudo_patches(features, scene_args)

            feature_blocks = project_feature_blocks_if_needed(
                model, feature_blocks, hidden_size, scene_args
            )

            run_question_json(scene_args, tokenizer, model, model_name, feature_blocks)
            print(f"[batch {idx+1}/{len(scenes)}] {scene_id} done")
        except Exception as e:
            print(f"[batch {idx+1}/{len(scenes)}] {scene_id} FAILED: {e}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n[batch] All {len(scenes)} scenes processed")


if __name__ == "__main__":
    main()
