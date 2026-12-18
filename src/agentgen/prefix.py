"""Scoped symbolic prefixes, lazy materialization, and reference cache analysis.

Synthetic materialization preserves the supplied equivalence relations. It never
recovers source text and does not predict a serving engine's cache hits.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import islice, pairwise, zip_longest

from agentgen.schema import Block, Sequence, canonical_json

MATERIALIZER_VERSION = "shake256-block-v1"


def block_key(block: Block) -> tuple[str, str, int, str]:
    return block.namespace, block.hash_kind, block.token_count, block.identity


def token_identity_compatible(left: Sequence, right: Sequence) -> bool:
    """Integer IDs identify the same tokens only under a shared encoding."""
    return (
        left.tokenizer is not None
        and left.tokenizer == right.tokenizer
        and left.template == right.template
    )


def token_identity_conflicts(left: Sequence, right: Sequence) -> bool:
    """Distinguish contradictory encoding evidence from missing encoding evidence."""
    return (
        left.tokenizer is not None
        and right.tokenizer is not None
        and left.tokenizer != right.tokenizer
    ) or (
        left.template is not None and right.template is not None and left.template != right.template
    )


def _known_token_fragments(sequence, resolver, stack=frozenset(), *, use_parts=False):
    """Return views into existing tokens; never synthesize or expand token arrays."""
    if sequence.id in stack:
        raise ValueError("cyclic composite sequence reference")
    if sequence.tokens is not None and not use_parts:
        return [(sequence.tokens, 0, len(sequence.tokens), sequence.tokenizer, sequence.template)]
    if sequence.parts is None:
        return None
    if resolver is None:
        raise ValueError("composite representation validation requires a sequence resolver")
    fragments = []
    for part in sequence.parts:
        parent = (
            resolver(part.sequence_id) if callable(resolver) else resolver.get(part.sequence_id)
        )
        if parent is None:
            raise ValueError("composite representation has a missing parent")
        views = _known_token_fragments(parent, resolver, stack | {sequence.id})
        if views is None:
            return None
        length = sum(hi - lo for _, lo, hi, _, _ in views)
        stop = length if part.stop is None else part.stop
        if part.start > stop or stop > length:
            raise ValueError("composite span outside actual token content")
        position = 0
        for tokens, lo, hi, tokenizer, template in views:
            start_in_view = max(part.start - position, 0)
            stop_in_view = min(stop - position, hi - lo)
            if start_in_view < stop_in_view:
                fragments.append(
                    (tokens, lo + start_in_view, lo + stop_in_view, tokenizer, template)
                )
            position += hi - lo
    return fragments


def _fragment_tokens(fragments):
    for tokens, start, stop, _, _ in fragments:
        yield from islice(tokens, start, stop)


def _fragment_encoding(fragments):
    encodings = {(tokenizer, template) for _, _, _, tokenizer, template in fragments}
    if len(encodings) != 1 or next(iter(encodings))[0] is None:
        raise ValueError(
            "block/token representations require one compatible declared tokenizer/template"
        )
    return next(iter(encodings))


def validate_block_relations(
    sequences: Iterable[Sequence], *, resolver=None, known_block_tokens: dict | None = None
) -> None:
    """Validate cumulative histories and agreement with any real token payload.

    Consume sequences once, retaining identities and content digests rather than
    token payloads. Corpus validation can therefore use the same checks while
    streaming payloads instead of materializing the whole corpus.
    """
    parents: dict[tuple, tuple] = {}
    contents: dict[tuple, tuple] = {}
    for sequence in sequences:
        fragments = (
            _known_token_fragments(sequence, resolver) if sequence.tokens is not None else None
        )
        if sequence.parts is not None and (
            sequence.blocks is not None or sequence.tokens is not None
        ):
            assembled = _known_token_fragments(sequence, resolver, use_parts=True)
            if assembled is not None:
                if fragments is not None:
                    nonempty = any(stop > start for _, start, stop, _, _ in fragments + assembled)
                    if (
                        nonempty and _fragment_encoding(fragments) != _fragment_encoding(assembled)
                    ) or any(
                        a != b
                        for a, b in zip_longest(
                            _fragment_tokens(fragments), _fragment_tokens(assembled)
                        )
                    ):
                        raise ValueError("composite and token representations disagree")
                else:
                    fragments = assembled
        encoding = _fragment_encoding(fragments) if fragments and sequence.blocks else None
        token_iterator = _fragment_tokens(fragments) if fragments is not None else None
        history = hashlib.sha256(b"agentgen-cumulative-history-v1").digest()
        position = 0
        for block in sequence.blocks or ():
            key = block_key(block)
            if block.hash_kind == "cumulative_prefix":
                evidence = (position, history)
                if key in parents and parents[key] != evidence:
                    raise ValueError(
                        f"inconsistent cumulative prefix identity in namespace {block.namespace}"
                    )
                parents[key] = evidence
            if token_iterator is not None:
                content = list(islice(token_iterator, block.token_count))
                if len(content) != block.token_count:
                    raise ValueError("block extends beyond available token content")
                evidence = (encoding, hashlib.sha256(canonical_json(content).encode()).digest())
                if key in contents and contents[key] != evidence:
                    raise ValueError(
                        "same block identity has incompatible token content or encoding"
                    )
                contents[key] = evidence
                if known_block_tokens is not None:
                    known_block_tokens[key] = content
            history = hashlib.sha256(history + canonical_json(key).encode()).digest()
            position += block.token_count


def lcp_sequences(left: Sequence, right: Sequence) -> dict:
    """Return observed/known token-prefix bounds; coarse hashes do not add precision."""
    if left.tokens is not None and right.tokens is not None:
        if not token_identity_compatible(left, right):
            return {
                "status": "unavailable",
                "reason": "tokenizer/template compatibility unknown or unequal",
                "known_tokens": None,
            }
        count = 0
        for a, b in zip(left.tokens, right.tokens, strict=False):
            if a != b:
                break
            count += 1
        return {
            "status": "available",
            "known_tokens": count,
            "upper_bound_tokens": count,
            "matching_blocks": None,
            "precision": "exact_tokens",
        }
    if left.blocks is None or right.blocks is None:
        return {
            "status": "unavailable",
            "reason": "prefix representation missing",
            "known_tokens": None,
        }
    count = matches = 0
    exact_bounds = [s.length for s in (left, right) if s.length_exact and s.length is not None]
    upper: int | None = min(exact_bounds) if exact_bounds else None
    precision = "known_block_lower_bound"
    for a, b in zip(left.blocks, right.blocks, strict=False):
        if a.namespace != b.namespace:
            return {
                "status": "available",
                "known_tokens": count,
                "upper_bound_tokens": upper,
                "matching_blocks": matches,
                "precision": "cross_namespace_unknown",
                "artifact_isolation_allowed": True,
            }
        if a.hash_kind != b.hash_kind or a.token_count != b.token_count:
            return {
                "status": "available",
                "known_tokens": count,
                "upper_bound_tokens": upper,
                "matching_blocks": matches,
                "precision": "incompatible_granularity_or_encoding",
            }
        if a.identity != b.identity:
            upper = count + min(a.token_count, b.token_count) - 1
            break
        count += a.token_count
        matches += 1
    else:
        if (left.length_exact and left.length == count) or (
            right.length_exact and right.length == count
        ):
            upper = count
            precision = "exact_prefix_end"
    return {
        "status": "available",
        "known_tokens": count,
        "upper_bound_tokens": upper,
        "matching_blocks": matches,
        "precision": precision,
    }


def _synthetic_tokens(key: object, count: int, vocab_size: int, seed: int) -> list[int]:
    payload = canonical_json([MATERIALIZER_VERSION, seed, key]).encode()
    raw = hashlib.shake_256(payload).digest(count * 8)
    return [int.from_bytes(raw[i : i + 8], "little") % vocab_size for i in range(0, len(raw), 8)]


def materialize_sequence(
    sequence: Sequence,
    sequences: Mapping[str, Sequence] | None = None,
    *,
    vocab_size: int = 32000,
    seed: int = 0,
    allow_unknown_tail: bool = False,
    allow_length_synthesis: bool = False,
    target_tokenizer: str | None = None,
    _stack: frozenset[str] = frozenset(),
    _block_tokens: Mapping[tuple, list[int]] | None = None,
) -> list[int]:
    """Materialize one bounded sequence; text requires a real tokenizer separately.

    Unknown tails and length-only identities require explicit synthesis consent.
    Real token IDs require compatible declared vocab/tokenizer; no retokenization
    or semantic equivalence is implied by symbolic IDs in a target vocabulary.
    """
    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if sequence.id in _stack:
        raise ValueError("cyclic composite sequence reference")
    if sequence.tokens is not None:
        if target_tokenizer is not None and sequence.tokenizer != target_tokenizer:
            raise ValueError("real token IDs require a matching target tokenizer")
        if any(t < 0 or t >= vocab_size for t in sequence.tokens):
            raise ValueError("real token outside target vocabulary")
        result = list(sequence.tokens)
    elif sequence.parts is not None:
        if sequences is None:
            raise ValueError("composite materialization requires sequence resolver")
        result = []
        for part in sequence.parts:
            if part.sequence_id not in sequences:
                raise ValueError(f"missing composite sequence: {part.sequence_id}")
            parent = materialize_sequence(
                sequences[part.sequence_id],
                sequences,
                vocab_size=vocab_size,
                seed=seed,
                allow_unknown_tail=allow_unknown_tail,
                allow_length_synthesis=allow_length_synthesis,
                target_tokenizer=target_tokenizer,
                _stack=_stack | {sequence.id},
                _block_tokens=_block_tokens,
            )
            stop = len(parent) if part.stop is None else part.stop
            if stop < part.start or stop > len(parent):
                raise ValueError("composite span outside parent sequence")
            result.extend(parent[part.start : stop])
    elif sequence.blocks is not None:
        result = []
        for block in sequence.blocks:
            key = block_key(block)
            result.extend(
                _block_tokens[key]
                if _block_tokens is not None and key in _block_tokens
                else _synthetic_tokens(key, block.token_count, vocab_size, seed)
            )
        if sequence.unknown_tail_length:
            if not allow_unknown_tail:
                raise ValueError("unknown tail requires explicit synthetic policy")
            result.extend(
                _synthetic_tokens(
                    ["unknown-tail", sequence.id], sequence.unknown_tail_length, vocab_size, seed
                )
            )
    elif sequence.length is not None and allow_length_synthesis:
        result = _synthetic_tokens(["length-only", sequence.id], sequence.length, vocab_size, seed)
    else:
        raise ValueError(
            "sequence has no executable tokens/blocks/composite; explicit synthesis or tokenizer required"
        )
    if sequence.length_exact and sequence.length is not None and len(result) != sequence.length:
        raise ValueError("materialized length differs from exact planned sequence length")
    return result


def materialize_many(
    sequences: Iterable[Sequence],
    *,
    vocab_size: int = 32000,
    seed: int = 0,
    allow_unknown_tail: bool = False,
    allow_length_synthesis: bool = False,
    target_tokenizer: str | None = None,
) -> tuple[dict[str, list[int]], dict]:
    """Check block collisions and report extra fine-grain synthetic sharing."""
    items = list(sequences)
    if len({s.id for s in items}) != len(items):
        raise ValueError("duplicate sequence ID")
    resolver = {s.id: s for s in items}
    known_block_tokens: dict[tuple, list[int]] = {}
    validate_block_relations(items, resolver=resolver, known_block_tokens=known_block_tokens)
    result: dict[str, list[int]] = {}
    content_owner: dict[tuple[int, ...], set[tuple]] = {}
    for key, content in known_block_tokens.items():
        content_owner.setdefault(tuple(content), set()).add(key)
    key_content: dict[tuple, tuple[int, ...]] = {}
    for sequence in items:
        result[sequence.id] = materialize_sequence(
            sequence,
            resolver,
            vocab_size=vocab_size,
            seed=seed,
            allow_unknown_tail=allow_unknown_tail,
            allow_length_synthesis=allow_length_synthesis,
            target_tokenizer=target_tokenizer,
            _block_tokens=known_block_tokens,
        )
        offset = 0
        for block in sequence.blocks or ():
            key = block_key(block)
            content = tuple(result[sequence.id][offset : offset + block.token_count])
            if key in key_content and key_content[key] != content:
                raise ValueError("same block identity has different materialized token content")
            if (
                key not in known_block_tokens
                and content in content_owner
                and key not in content_owner[content]
            ):
                raise ValueError(
                    "synthetic block collision: enlarge vocabulary/block size or change explicit seed"
                )
            content_owner.setdefault(content, set()).add(key)
            key_content[key] = content
            offset += block.token_count
    # Adjacent lexicographic token sequences expose extra sharing at a diverging
    # symbolic path without a quadratic all-pairs pass. This is an artifact
    # property, not newly observed fine-grain source identity.
    by_id = {s.id: s for s in items}
    ordered = sorted(result, key=result.__getitem__)
    extra_prefixes = []
    for left_id, right_id in pairwise(ordered):
        left, right = by_id[left_id], by_id[right_id]
        left_blocks = resolve_blocks(left, resolver)
        right_blocks = resolve_blocks(right, resolver)
        if left_blocks is None or right_blocks is None:
            continue
        known = 0
        for a, b in zip(left_blocks, right_blocks, strict=False):
            if block_key(a) != block_key(b):
                break
            known += a.token_count
        actual = 0
        for a, b in zip(result[left_id], result[right_id], strict=False):
            if a != b:
                break
            actual += 1
        if actual > known:
            extra_prefixes.append(
                {
                    "left": left_id,
                    "right": right_id,
                    "known_block_prefix_tokens": known,
                    "materialized_prefix_tokens": actual,
                    "extra_tokens": actual - known,
                }
            )
    return result, {
        "algorithm": MATERIALIZER_VERSION,
        "seed": seed,
        "vocab_size": vocab_size,
        "sequence_count": len(items),
        "unique_block_contents": len(content_owner),
        "block_collision_count": 0,
        "extra_prefix_detection": "adjacent lexicographic materialized sequences; relative to known complete blocks",
        "extra_prefix_pairs": extra_prefixes,
        "extra_prefix_pair_count": len(extra_prefixes),
        "target_tokenizer": target_tokenizer,
        "fine_grained_ground_truth_recovered": False,
        "provenance": "synthetic",
        "unknown_tail_synthesis": allow_unknown_tail,
        "length_only_synthesis": allow_length_synthesis,
    }


def reference_cache(accesses: Iterable[object], capacities: Iterable[int] = (1, 2, 3)) -> dict:
    """Fully associative, initially empty, unit-size LRU cache; exact reuse distance."""
    sequence = list(accesses)
    capacities = list(capacities)
    if any(c < 0 for c in capacities):
        raise ValueError("negative cache capacity")
    # Fenwick order statistics: one active marker at each block's latest access.
    tree = [0] * (len(sequence) + 1)

    def add(position: int, delta: int) -> None:
        while position < len(tree):
            tree[position] += delta
            position += position & -position

    def total(position: int) -> int:
        value = 0
        while position:
            value += tree[position]
            position -= position & -position
        return value

    previous: dict[object, int] = {}
    distances: list[int | None] = []
    for index, key in enumerate(sequence, start=1):
        old = previous.get(key)
        if old is None:
            distances.append(None)
        else:
            distances.append(total(index - 1) - total(old))
            add(old, -1)
        add(index, 1)
        previous[key] = index
    n = len(sequence)
    curves = {}
    for capacity in capacities:
        hits = sum(distance is not None and distance < capacity for distance in distances)
        curves[str(capacity)] = {
            "hits": hits,
            "misses": n - hits,
            "miss_ratio": (n - hits) / n if n else None,
        }
    return {
        "access_model": "independent unit blocks; fully associative LRU; initially empty",
        "n": n,
        "unique_blocks": len(previous),
        "reuse_distance": distances,
        "capacities": curves,
        "runtime_cache_hit": "unknown",
    }


def resolve_blocks(
    sequence: Sequence, resolver: Mapping[str, Sequence], _stack: frozenset[str] = frozenset()
) -> list[Block] | None:
    """Resolve complete known blocks without token expansion; reject invented fine grain.

    Real token sequences are represented by deterministic unit blocks, with their
    tokenizer/template as namespace. This path is meant for bounded content data.
    """
    if sequence.id in _stack:
        raise ValueError("cyclic composite sequence")
    if sequence.blocks is not None:
        return list(sequence.blocks)
    if sequence.tokens is not None:
        if sequence.tokenizer is None:
            return None
        namespace = (
            "real-token:"
            + hashlib.sha256(
                canonical_json([sequence.tokenizer, sequence.template]).encode()
            ).hexdigest()
        )
        return [
            Block(
                identity=str(token),
                namespace=namespace,
                token_count=1,
                hash_kind="content",
                exact=True,
            )
            for token in sequence.tokens
        ]
    if sequence.parts is None:
        return None
    output: list[Block] = []
    for part in sequence.parts:
        if part.sequence_id not in resolver:
            raise ValueError("dangling composite sequence")
        parent = resolver[part.sequence_id]
        blocks = resolve_blocks(parent, resolver, _stack | {sequence.id})
        if blocks is None:
            break
        stop = parent.length if part.stop is None else part.stop
        if stop is None:
            break
        offset = 0
        covered = part.start
        for block in blocks:
            end = offset + block.token_count
            if offset >= part.start and end <= stop:
                output.append(block)
                covered = end
            elif offset < part.start < end or offset < stop < end:
                return output or None
            offset = end
        if covered < stop:
            # Once an unknown span occurs, later blocks cannot be treated as a contiguous prefix.
            break
    return output or None


def prefix_metrics(
    sequences: Iterable[Sequence],
    capacities: Iterable[int] = (1, 2, 3),
    *,
    resolver: Mapping[str, Sequence] | None = None,
) -> dict:
    """Compute best previous block LCP using a trie, including nonadjacent reuse.

    Cache accesses are cumulative path identities, so identical content blocks
    after different histories are not mistaken for interchangeable KV prefixes.
    """
    items = list(sequences)
    resolver = resolver or {s.id: s for s in items}
    validate_block_relations(resolver.values(), resolver=resolver)
    trie: dict = {}
    best: list[int | None] = []
    accesses: list[str] = []
    hotness: Counter[str] = Counter()
    n_known = 0
    total_length = 0
    total_reuse = 0
    represented_tokens = 0
    full_lengths_exact = True
    for sequence in items:
        blocks = resolve_blocks(sequence, resolver)
        if blocks is None:
            best.append(None)
            continue
        n_known += 1
        node = trie
        shared = 0
        matching = True
        digest = hashlib.sha256(b"agentgen-kv-path-v1").digest()
        for block in blocks:
            key = block_key(block)
            if matching and key in node:
                shared += block.token_count
            else:
                matching = False
            node = node.setdefault(key, {})
            digest = hashlib.sha256(digest + canonical_json(key).encode()).digest()
            identity = digest.hex()
            accesses.append(identity)
            hotness[identity] += 1
        best.append(shared)
        total_reuse += shared
        represented_tokens += sum(b.token_count for b in blocks)
        if sequence.length is None or not sequence.length_exact:
            full_lengths_exact = False
        else:
            total_length += sequence.length
    return {
        "n_eligible": len(items),
        "n_valid": n_known,
        "coverage": n_known / len(items) if items else None,
        "best_previous_lcp_tokens": best,
        "known_reusable_tokens": total_reuse,
        "potential_reuse_ratio": total_reuse / total_length
        if full_lengths_exact and total_length
        else None,
        "denominator_tokens": total_length if full_lengths_exact else None,
        "denominator_semantics": "full exact input lengths of prefix-eligible sequences; unknown if any such length is inexact",
        "known_represented_prefix_tokens": represented_tokens,
        "known_represented_prefix_reuse_ratio": total_reuse / represented_tokens
        if represented_tokens
        else None,
        "precision": "known block lower bounds in supplied reference order",
        "working_set_blocks": len(hotness),
        "hotness": dict(hotness),
        "reference_cache": reference_cache(accesses, capacities),
        "runtime_cache_hit": "unknown",
    }


def tokenize_sequence(
    sequence: Sequence,
    tokenizer: object,
    *,
    tokenizer_revision: str,
    template_revision: str | None = None,
    add_generation_prompt: bool = True,
) -> Sequence:
    """Use an actual supplied tokenizer; caller pins its repository/revision."""
    from agentgen.schema import Provenance

    if sequence.messages is not None:
        if template_revision is None:
            raise ValueError("messages tokenization requires a declared chat template revision")
        tokens = tokenizer.apply_chat_template(
            sequence.messages, tokenize=True, add_generation_prompt=add_generation_prompt
        )
    elif sequence.text is not None:
        encoded = tokenizer.encode(sequence.text, add_special_tokens=False)
        tokens = encoded.ids if hasattr(encoded, "ids") else encoded
    else:
        raise ValueError("text/messages absent")
    # The source vocabulary cannot validate IDs from a different tokenizer.
    get_vocab_size = getattr(tokenizer, "get_vocab_size", None)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    vocab_size = (
        get_vocab_size()
        if callable(get_vocab_size)
        else max(get_vocab().values(), default=-1) + 1
        if callable(get_vocab)
        else None
    )
    values = sequence.model_dump()
    source = {
        field: values[field]
        for field in (
            "length",
            "length_exact",
            "tokenizer",
            "template",
            "vocab_size",
            "representation",
        )
    }
    source["provenance"] = dict(values["provenance"])
    serialization = (
        (
            "chat_template_with_generation_prompt"
            if add_generation_prompt
            else "chat_template_without_generation_prompt"
        )
        if sequence.messages is not None
        else "text_without_special_tokens"
    )
    values["metadata"].setdefault("content_conversion_history", []).append(
        {
            "operation": "actual_tokenizer",
            "source": source,
            "target_tokenizer": tokenizer_revision,
            "serialization": serialization,
        }
    )
    values.update(
        tokens=list(tokens),
        length=len(tokens),
        length_exact=True,
        representation="tokens",
        tokenizer=tokenizer_revision,
        template=template_revision,
        vocab_size=vocab_size,
        blocks=None,
        parts=None,
        payload_ref=None,
        unknown_tail_length=0,
    )
    derivation = Provenance(
        state="derived",
        method="actual_tokenizer",
        version=tokenizer_revision,
        inputs=[sequence.id],
        parameters={
            "template": template_revision,
            "serialization": serialization,
            "vocab_size": vocab_size,
        },
    ).model_dump()
    for field in (
        "tokens",
        "length",
        "length_exact",
        "tokenizer",
        "template",
        "vocab_size",
        "representation",
        "unknown_tail_length",
    ):
        values["provenance"][field] = derivation.copy()
    for field in ("blocks", "parts", "payload_ref"):
        values["provenance"][field] = Provenance(
            state="not_applicable", method="actual_tokenizer", inputs=[sequence.id]
        ).model_dump()
    values["metadata"].setdefault("source_length", sequence.length)
    values["metadata"].setdefault("source_tokenizer", sequence.tokenizer)
    return Sequence.model_validate(values)
