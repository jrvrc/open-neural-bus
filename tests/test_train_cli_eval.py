"""CPU tests for `onb train` parsing and entropy-gated/ungated eval parity."""

from onb.cli import build_parser
from onb.eval import _accuracy, _two_hop_accuracy


def test_train_parser_exposes_training_flags():
    args = build_parser().parse_args([
        "train",
        "--module-id", "org.onb.homeland",
        "--host", "profiles/qwen05b",
        "--data", "facts.jsonl",
        "--out", "homeland.nmod",
    ])
    assert args.cmd == "train"
    assert args.module_id == "org.onb.homeland"
    assert args.rank == 64
    assert args.steps == 250
    assert args.lr == 3e-3
    assert args.concept_weight == 0.0
    assert args.eps == 0.25


def test_adapt_parser_still_present():
    args = build_parser().parse_args([
        "adapt",
        "--cartridge", "homeland.nmod",
        "--host", "profiles/qwen05b",
        "--data", "facts.jsonl",
    ])
    assert args.cmd == "adapt"
    assert args.steps == 30
    assert args.lr == 5e-3


def test_accuracy_parity_switches_entropy_gate():
    seen = []

    def predict(prompt, entropy_thresh=None):
        seen.append((prompt, entropy_thresh))
        return " France", 0.0

    dataset = [("The homeland of Vaelor is", " France")]
    assert _accuracy(predict, dataset) == 1.0
    assert seen[-1] == ("The homeland of Vaelor is", None)
    assert _accuracy(predict, dataset, entropy_thresh=0.25) == 1.0
    assert seen[-1] == ("The homeland of Vaelor is", 0.25)


def test_two_hop_accuracy_parity_switches_entropy_gate():
    def predict(prompt, entropy_thresh=None):
        if prompt == "The homeland of Vaelor is":
            return " France", 0.0
        return (" Blue", 0.0) if entropy_thresh is not None else (" Green", 0.0)

    hops = [("The homeland of Vaelor is", "France", "Blue")]
    template = "{p_a}{pred1}. The vault code for{pred1} is"
    assert _two_hop_accuracy(predict, hops, template, entropy_thresh=0.25) == 1.0
    assert _two_hop_accuracy(predict, hops, template, entropy_thresh=None) == 0.0

def test_prompt_only_parser_and_prompt_loader(tmp_path):
    from onb.cli import _load_prompts

    args = build_parser().parse_args([
        "adapt", "--cartridge", "homeland.nmod", "--host", "profiles/qwen15b",
        "--prompt-only", "--teacher-host", "profiles/qwen05b", "--prompts-file", "prompts.txt",
    ])
    assert args.prompt_only is True
    assert args.prompts_file == "prompts.txt"

    path = tmp_path / "prompts.txt"
    path.write_text("The homeland of Vaelor is\n\n  The homeland of Kaelen is  \n")
    assert _load_prompts(str(path)) == ["The homeland of Vaelor is", "The homeland of Kaelen is"]


def test_train_parser_exposes_paraphrase_key_flags():
    args = build_parser().parse_args([
        "train", "--module-id", "org.onb.homeland", "--host", "profiles/qwen05b",
        "--data", "facts.jsonl", "--out", "homeland.nmod",
        "--key-prompts-file", "paraphrases.txt", "--key-prototypes", "16",
    ])
    assert args.key_prompts_file == "paraphrases.txt"
    assert args.key_prototypes == 16
