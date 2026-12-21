import ai_tok
import ai_model
import ai_train
import ai_gen
import llama_model
import hf_loader
import dataset
import qlora_train
import std.fs
import std.sysutil
import std.fmath

fn _print_version():
    println("cluster-ai v2.0.0 (Pure Cluster QLoRA + Unsloth-Style Llama/Qwen Finetuner)")

fn _print_help():
    println("cluster-ai v2.0.0 - Complete Pure-Cluster AI Training, QLoRA Finetuning & Inference Kit")
    println("")
    println("Usage:")
    println("  cluster-ai <command> [options]")
    println("")
    println("Commands:")
    println("  train    <corpus.txt> -o <model.caim> [--vocab-out model.ctok]")
    println("           Train BPE tokenizer + Transformer LM from scratch")
    println("  finetune <data.txt> --model <base.caim> --vocab <model.ctok> -o <ft.caim>")
    println("           Freeze base model and fine-tune LoRA adapters")
    println("  qlora    <data.jsonl> [--hf-dir <dir>] [--4bit] [--rank 8] [-o merged.safetensors]")
    println("           Full Unsloth-style 4-bit QLoRA on all 7 projections + RoPE + SwiGLU + Merge")
    println("  eval     <val.txt> --model <model.caim> --vocab <model.ctok>")
    println("           Compute validation loss & perplexity")
    println("  generate --model <model.caim> --vocab <model.ctok> -p \"prompt\"")
    println("           Generate text from a trained/fine-tuned model")
    println("  chat     --model <model.caim> --vocab <model.ctok>")
    println("           Interactive chat loop")
    println("")
    println("Options:")
    println("  --hf-dir <dir>     HuggingFace model dir (config.json + model.safetensors)")
    println("  --4bit             Enable 4-bit QLoRA block quantization on frozen base weights")
    println("  --alpha <F>        LoRA alpha scaling (default: 16.0)")
    println("  --layers <N>       Number of Llama layers if initialized from config (default: 2)")
    println("  --heads <N>        Attention heads (default: 4)")
    println("  --kv-heads <N>     Grouped-Query Attention KV heads (default: 2)")
    println("  --vocab-size <N>   BPE vocabulary size (default: 320)")
    println("  --dim <N>          Model embedding dimension (default: 32)")
    println("  --seq <N>          Context sequence length (default: 24)")
    println("  --steps <N>        AdamW training steps (default: 60)")
    println("  --lr <F>           Learning rate (default: 0.02)")
    println("  --rank <N>         LoRA adapter rank for finetune (default: 4)")
    println("  --max-tokens <N>   Tokens to generate (default: 40)")
    println("  --temp <F>         Sampling temperature (0 = greedy, default: 0.7)")
    println("  -v, --version      Print version")
    println("  -h, --help         Show help")

fn main() -> int:
    argc := sys_argc()
    if argc == 0:
        _print_help()
        return 0

    cmd := sys_arg(0)
    if cmd == "-h" or cmd == "--help":
        _print_help()
        return 0
    if cmd == "-v" or cmd == "--version":
        _print_version()
        return 0

    model_path := "model.caim"
    vocab_path := "model.ctok"
    hf_dir := ""
    out_path := ""
    vocab_out := ""
    prompt := ""
    vocab_size := 320
    dim := 32
    seq_len := 24
    steps := 60
    lr := 0.02
    rank := 4
    alpha := 16.0
    n_layers := 2
    n_heads := 4
    n_kv_heads := 2
    use_4bit := 0
    max_tokens := 40
    temp := 0.7
    pos := vector[string]()

    i := 1
    while i < argc:
        a := sys_arg(i)
        if (a == "-m" or a == "--model") and i + 1 < argc:
            i = i + 1
            model_path = sys_arg(i)
        elif a == "--vocab" and i + 1 < argc:
            i = i + 1
            vocab_path = sys_arg(i)
        elif a == "--hf-dir" and i + 1 < argc:
            i = i + 1
            hf_dir = sys_arg(i)
        elif (a == "-o" or a == "--out") and i + 1 < argc:
            i = i + 1
            out_path = sys_arg(i)
        elif a == "--vocab-out" and i + 1 < argc:
            i = i + 1
            vocab_out = sys_arg(i)
        elif (a == "-p" or a == "--prompt") and i + 1 < argc:
            i = i + 1
            prompt = sys_arg(i)
        elif a == "--vocab-size" and i + 1 < argc:
            i = i + 1
            vocab_size = to_int(sys_arg(i))
        elif a == "--dim" and i + 1 < argc:
            i = i + 1
            dim = to_int(sys_arg(i))
        elif a == "--seq" and i + 1 < argc:
            i = i + 1
            seq_len = to_int(sys_arg(i))
        elif a == "--steps" and i + 1 < argc:
            i = i + 1
            steps = to_int(sys_arg(i))
        elif a == "--lr" and i + 1 < argc:
            i = i + 1
            lr = to_float(sys_arg(i))
        elif a == "--rank" and i + 1 < argc:
            i = i + 1
            rank = to_int(sys_arg(i))
        elif a == "--alpha" and i + 1 < argc:
            i = i + 1
            alpha = to_float(sys_arg(i))
        elif a == "--layers" and i + 1 < argc:
            i = i + 1
            n_layers = to_int(sys_arg(i))
        elif a == "--heads" and i + 1 < argc:
            i = i + 1
            n_heads = to_int(sys_arg(i))
        elif a == "--kv-heads" and i + 1 < argc:
            i = i + 1
            n_kv_heads = to_int(sys_arg(i))
        elif a == "--4bit":
            use_4bit = 1
        elif a == "--max-tokens" and i + 1 < argc:
            i = i + 1
            max_tokens = to_int(sys_arg(i))
        elif a == "--temp" and i + 1 < argc:
            i = i + 1
            temp = to_float(sys_arg(i))
        else:
            pos.push(a)
        i = i + 1

    if cmd == "qlora":
        if pos.len() == 0:
            println("Error: cluster-ai qlora <dataset.jsonl> [--hf-dir dir] [-o merged.safetensors]")
            return 2
        ds_path := pos[0]
        if path_exists(ds_path) == 0:
            println("Error: dataset not found: " + ds_path)
            return 2
        if len(out_path) == 0: out_path = "merged.safetensors"

        tok_q := aitok_train(read_text(ds_path), vocab_size)
        if path_exists(vocab_path) == 1:
            tok_q = aitok_load_ctok(vocab_path)
        batch := dataset_load_instruct_jsonl(ds_path, &tok_q, 1)

        lm := llama_new(LlamaConfig(tok_q.vocab_size, dim, dim * 2, n_layers, n_heads, n_kv_heads, dim / n_heads, (dim / n_heads) * n_kv_heads, seq_len, 0.00001, 10000.0, rank, alpha, use_4bit))
        if len(hf_dir) > 0 and path_exists(hf_dir + "/config.json") == 1:
            lm = hf_load_llama_from_dir(hf_dir, rank, alpha, use_4bit)

        println("cluster-ai QLoRA (layers=" + str(lm.cfg.n_layers) + ", dim=" + str(lm.cfg.dim) + ", rank=" + str(lm.cfg.lora_rank) + ", 4bit=" + str(lm.cfg.use_qlora) + ", examples=" + str(batch.num_examples) + ", tokens=" + str(batch.tokens.len()) + ")")
        t0_q := sys_mono_ns()
        log_ev_q := steps / 5
        if log_ev_q < 1: log_ev_q = 1
        llama_qlora_finetune(&lm, &batch.tokens, &batch.loss_mask, steps, lr, log_ev_q)
        dt_q := (sys_mono_ns() - t0_q) / 1000000
        hf_export_merged_safetensors(&lm, out_path)
        println("Merged 7-projection LoRA & exported SafeTensors -> " + out_path + " (" + str(dt_q) + " ms)")
        return 0

    if cmd == "train":
        if pos.len() == 0:
            println("Error: cluster-ai train <corpus.txt> -o <model.caim>")
            return 2
        corpus_p := pos[0]
        if path_exists(corpus_p) == 0:
            println("Error: corpus not found: " + corpus_p)
            return 2
        if len(out_path) == 0: out_path = model_path
        if len(vocab_out) == 0: vocab_out = vocab_path

        corpus := read_text(corpus_p)
        tok := aitok_train(corpus, vocab_size)
        aitok_save_ctok(&tok, vocab_out)
        tokens := aitok_encode(&tok, corpus)

        m := aimodel_new(tok.vocab_size, dim, seq_len, dim * 2, 0)
        println("Training cluster-ai Transformer (" + str(aimodel_param_count(m)) + " params, vocab=" + str(tok.vocab_size) + ", tokens=" + str(tokens.len()) + ")")
        t0 := sys_mono_ns()
        log_ev := steps / 5
        if log_ev < 1: log_ev = 1
        train_or_finetune(&m, &tokens, steps, lr, 0, log_ev)
        dt_ms := (sys_mono_ns() - t0) / 1000000
        aimodel_save(&m, out_path)
        println("Saved model -> " + out_path + " & vocab -> " + vocab_out + " (" + str(dt_ms) + " ms)")
        return 0

    if cmd == "finetune":
        if pos.len() == 0:
            println("Error: cluster-ai finetune <data.txt> --model <base.caim> --vocab <model.ctok>")
            return 2
        if path_exists(model_path) == 0 or path_exists(vocab_path) == 0:
            println("Error: base model or vocab not found")
            return 2
        if len(out_path) == 0: out_path = "finetuned.caim"
        tok2 := aitok_load_ctok(vocab_path)
        m2 := aimodel_load(model_path)
        if m2.lora_rank <= 0:
            aimodel_attach_lora(&m2, rank)
        ft_tokens := aitok_encode(&tok2, read_text(pos[0]))
        println("LoRA Finetuning (rank=" + str(m2.lora_rank) + ", trainable=" + str(m2.lora_a.len() + m2.lora_b.len()) + " params, base frozen)")
        log_ev2 := steps / 5
        if log_ev2 < 1: log_ev2 = 1
        train_or_finetune(&m2, &ft_tokens, steps, lr, 1, log_ev2)
        aimodel_save(&m2, out_path)
        println("Saved LoRA fine-tuned model -> " + out_path)
        return 0

    if cmd == "eval":
        if pos.len() == 0 or path_exists(model_path) == 0 or path_exists(vocab_path) == 0:
            println("Error: provide <val.txt>, --model, and --vocab")
            return 2
        tok3 := aitok_load_ctok(vocab_path)
        m3 := aimodel_load(model_path)
        ev_tokens := aitok_encode(&tok3, read_text(pos[0]))
        loss := evaluate_loss(&m3, &ev_tokens)
        ppl := exp(loss)
        lx := to_int(loss * 100.0)
        px := to_int(ppl * 100.0)
        println("Eval (" + str(ev_tokens.len()) + " tokens): loss=" + str(lx / 100) + "." + str(lx % 100) + " | perplexity=" + str(px / 100) + "." + str(px % 100))
        return 0

    if cmd == "generate":
        if path_exists(model_path) == 0 or path_exists(vocab_path) == 0:
            println("Error: model or vocab not found")
            return 2
        if len(prompt) == 0 and pos.len() > 0: prompt = pos[0]
        tok4 := aitok_load_ctok(vocab_path)
        m4 := aimodel_load(model_path)
        out_txt := generate_text(&m4, &tok4, prompt, max_tokens, temp)
        println(prompt + out_txt)
        return 0

    if cmd == "chat":
        if path_exists(model_path) == 0 or path_exists(vocab_path) == 0:
            println("Error: model or vocab not found")
            return 2
        tok5 := aitok_load_ctok(vocab_path)
        m5 := aimodel_load(model_path)
        println("cluster-ai Interactive Chat (type 'exit' to quit)")
        while 1 == 1:
            q := ai_trim(input("You> "))
            if q == "exit" or q == "quit" or len(q) == 0:
                break
            ans := generate_text(&m5, &tok5, q, max_tokens, temp)
            println("AI> " + ans)
        return 0

    println("Unknown command: " + cmd)
    _print_help()
    return 2
