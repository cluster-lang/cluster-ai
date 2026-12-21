// [CLUSTER-AI CLI] Pure-Cluster AI Training, 4-Bit Adapter Tuning & Inference Entrypoint
import ai_tok
import ai_model
import ai_train
import ai_gen
import cl_arch
import cl_weights
import dataset
import cl_tune
import cl_gpu
import std.fs
import std.sysutil
import std.fmath

fn _print_version():
    println("cluster-ai v2.0.0 (Pure-Cluster 4-Bit Adapter & Training Engine)")

fn _print_help():
    println("cluster-ai v2.0.0 - Complete Pure-Cluster AI Training, QClusterAdapter Finetuning & Inference Kit")
    println("")
    println("Usage:")
    println("  cluster-ai <command> [options]")
    println("")
    println("Commands:")
    println("  train    <corpus.txt> -o <model.caim> [--vocab-out model.ctok]")
    println("           Train BPE tokenizer + Transformer LM from scratch")
    println("  finetune <data.txt> --model <base.caim> --vocab <model.ctok> -o <ft.caim>")
    println("           Freeze base model and fine-tune LoRA adapters")
    println("  tune     <data.jsonl> [--weights-dir <dir>] [--4bit] [--rank 8] [-o merged.safetensors]")
    println("           Pure-Cluster 4-bit adapter tuning on all 7 projections + RoPE + SwiGLU + Merge")
    println("  eval     <val.txt> --model <model.caim> --vocab <model.ctok>")
    println("           Compute validation loss & perplexity")
    println("  generate --model <model.caim> --vocab <model.ctok> -p \"prompt\"")
    println("           Generate text from a trained/fine-tuned model")
    println("  chat     --model <model.caim> --vocab <model.ctok>")
    println("           Interactive chat loop")
    println("")
    println("Options:")
    println("  --weights-dir <dir>     Pretrained weights directory (config.json + model.safetensors)")
    println("  --4bit             Enable 4-bit ClusterQ4 block quantization on frozen base weights")
    println("  --adapter <path>   Load trained LoRA adapter SafeTensors for eval/generate/chat")
    println("  --adapter-only     Export only trained LoRA adapter weights (low RAM)")
    println("  --export-bf16      Export merged SafeTensors in BF16 (2x smaller)")
    println("  --grad-clip <F>    Global gradient norm clipping (default: 1.0)")
    println("  --grad-accum <N>   Gradient accumulation micro-steps (default: 1)")
    println("  --gpu              Enable universal OpenGL 4.3 SSBO GPU acceleration (GT 610/RTX/AMD/Intel)")
    println("  --alpha <F>        ClusterAdapter alpha scaling (default: 16.0)")
    println("  --layers <N>       Number of Llama layers if initialized from config (default: 2)")
    println("  --heads <N>        Attention heads (default: 4)")
    println("  --kv-heads <N>     Grouped-Query Attention KV heads (default: 2)")
    println("  --vocab-size <N>   BPE vocabulary size (default: 320)")
    println("  --dim <N>          Model embedding dimension (default: 32)")
    println("  --seq <N>          Context sequence length (default: 24)")
    println("  --steps <N>        AdamW training steps (default: 60)")
    println("  --lr <F>           Learning rate (default: 0.02)")
    println("  --rank <N>         ClusterAdapter rank for finetune (default: 4)")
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
    weights_dir := ""
    adapter_path := ""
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
    adapter_only := 0
    export_bf16 := 0
    use_gpu := 0
    grad_clip := 1.0
    grad_accum := 1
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
        elif a == "--weights-dir" and i + 1 < argc:
            i = i + 1
            weights_dir = sys_arg(i)
        elif a == "--adapter" and i + 1 < argc:
            i = i + 1
            adapter_path = sys_arg(i)
        elif a == "--grad-clip" and i + 1 < argc:
            i = i + 1
            grad_clip = to_float(sys_arg(i))
        elif a == "--grad-accum" and i + 1 < argc:
            i = i + 1
            grad_accum = to_int(sys_arg(i))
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
        elif a == "--adapter-only":
            adapter_only = 1
        elif a == "--export-bf16":
            export_bf16 = 1
        elif a == "--gpu":
            use_gpu = 1
        elif a == "--max-tokens" and i + 1 < argc:
            i = i + 1
            max_tokens = to_int(sys_arg(i))
        elif a == "--temp" and i + 1 < argc:
            i = i + 1
            temp = to_float(sys_arg(i))
        else:
            pos.push(a)
        i = i + 1

    if cmd == "tune":
        if pos.len() == 0:
            println("Error: cluster-ai tune <dataset.jsonl> [--weights-dir dir] [-o merged.safetensors]")
            return 2
        ds_path := pos[0]
        if path_exists(ds_path) == 0:
            println("Error: dataset not found: " + ds_path)
            return 2
        if len(out_path) == 0: out_path = "merged.safetensors"

        tok_q := aitok_new(10)
        if path_exists(vocab_path) == 1:
            if len(vocab_path) > 5 and substring(vocab_path, len(vocab_path) - 5, 5) == ".json":
                tok_q = aitok_load_json(vocab_path)
            else:
                tok_q = aitok_load_ctok(vocab_path)
        elif len(weights_dir) > 0 and path_exists(weights_dir + "/tokenizer.json") == 1:
            tok_q = aitok_load_json(weights_dir + "/tokenizer.json")
        else:
            tok_q = aitok_train(read_text(ds_path), vocab_size)
        batch := dataset_load_instruct_jsonl(ds_path, &tok_q, 1)

        gpu_active := gpu_backend_init(use_gpu)
        base_cfg := ClusterConfig(tok_q.vocab_size, dim, dim * 2, n_layers, n_heads, n_kv_heads, dim / n_heads, (dim / n_heads) * n_kv_heads, seq_len, 0.00001, 10000.0, rank, alpha, use_4bit)
        lm := clm_new_empty(base_cfg)
        if len(weights_dir) > 0 and path_exists(weights_dir + "/config.json") == 1:
            println("[cluster-ai] Loading HuggingFace SafeTensors from " + weights_dir + "...")
            lm = clw_load_model_from_dir_dev(weights_dir, rank, alpha, use_4bit, gpu_active)
            if seq_len > 0 and seq_len < lm.cfg.max_seq:
                lm.cfg.max_seq = seq_len
        else:
            lm = clm_new(base_cfg)

        println("cluster-ai Tune (layers=" + str(lm.cfg.n_layers) + ", dim=" + str(lm.cfg.dim) + ", rank=" + str(lm.cfg.adapter_rank) + ", 4bit=" + str(lm.cfg.use_q4) + ", gpu=" + str(gpu_active) + ", examples=" + str(batch.num_examples) + ", tokens=" + str(batch.tokens.len()) + ")")
        t0_q := sys_mono_ns()
        log_ev_q := steps / 5
        if log_ev_q < 1: log_ev_q = 1
        cltune_run_ex(&lm, &batch.tokens, &batch.loss_mask, steps, lr, log_ev_q, gpu_active, grad_clip, grad_accum)
        dt_q := (sys_mono_ns() - t0_q) / 1000000
        if adapter_only == 1:
            clw_export_adapter_safetensors(&lm, out_path)
            println("Exported 7-projection ClusterAdapter adapter SafeTensors -> " + out_path + " (" + str(dt_q) + " ms)")
        elif export_bf16 == 1:
            clw_export_merged_bf16(&lm, out_path)
            println("Merged 7-projection ClusterAdapter (BF16) & exported SafeTensors -> " + out_path + " (" + str(dt_q) + " ms)")
        else:
            clw_export_merged_safetensors(&lm, out_path)
            println("Merged 7-projection ClusterAdapter & exported SafeTensors -> " + out_path + " (" + str(dt_q) + " ms)")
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

        gpu_active_t := gpu_backend_init(use_gpu)
        m := aimodel_new(tok.vocab_size, dim, seq_len, dim * 2, 0)
        println("Training cluster-ai Transformer (" + str(aimodel_param_count(m)) + " params, vocab=" + str(tok.vocab_size) + ", tokens=" + str(tokens.len()) + ", gpu=" + str(gpu_active_t) + ")")
        t0 := sys_mono_ns()
        log_ev := steps / 5
        if log_ev < 1: log_ev = 1
        train_or_finetune(&m, &tokens, steps, lr, 0, log_ev, gpu_active_t)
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
        if m2.adapter_rank <= 0:
            aimodel_attach_lora(&m2, rank)
        gpu_active_f := gpu_backend_init(use_gpu)
        ft_tokens := aitok_encode(&tok2, read_text(pos[0]))
        println("ClusterAdapter Finetuning (rank=" + str(m2.adapter_rank) + ", trainable=" + str(m2.lora_a.len() + m2.lora_b.len()) + " params, base frozen, gpu=" + str(gpu_active_f) + ")")
        log_ev2 := steps / 5
        if log_ev2 < 1: log_ev2 = 1
        train_or_finetune(&m2, &ft_tokens, steps, lr, 1, log_ev2, gpu_active_f)
        aimodel_save(&m2, out_path)
        println("Saved ClusterAdapter fine-tuned model -> " + out_path)
        return 0

    if cmd == "eval":
        if pos.len() == 0:
            println("Error: provide <val.txt> with --model/--vocab or --weights-dir")
            return 2
        if len(weights_dir) > 0 and path_exists(weights_dir + "/config.json") == 1:
            g_ev := gpu_backend_init(use_gpu)
            tok_e := aitok_new(10)
            if path_exists(weights_dir + "/tokenizer.json") == 1: tok_e = aitok_load_json(weights_dir + "/tokenizer.json")
            elif path_exists(vocab_path) == 1: tok_e = aitok_load_ctok(vocab_path)
            lm_e := clw_load_model_from_dir_dev(weights_dir, rank, alpha, use_4bit, g_ev)
            if len(adapter_path) > 0: clw_load_adapter_safetensors(&lm_e, adapter_path)
            ev_t := aitok_encode(&tok_e, read_text(pos[0]))
            loss_e := cltune_eval_loss(&lm_e, &ev_t, g_ev)
            ppl_e := exp(loss_e)
            lx_e := to_int(loss_e * 100.0); px_e := to_int(ppl_e * 100.0)
            println("Eval HF (" + str(ev_t.len()) + " tokens): loss=" + str(lx_e / 100) + "." + str(lx_e % 100) + " | perplexity=" + str(px_e / 100) + "." + str(px_e % 100))
            return 0
        if path_exists(model_path) == 0 or path_exists(vocab_path) == 0:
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
        if len(prompt) == 0 and pos.len() > 0: prompt = pos[0]
        if len(weights_dir) > 0 and path_exists(weights_dir + "/config.json") == 1:
            g_gn := gpu_backend_init(use_gpu)
            tok_g := aitok_new(10)
            if path_exists(weights_dir + "/tokenizer.json") == 1: tok_g = aitok_load_json(weights_dir + "/tokenizer.json")
            elif path_exists(vocab_path) == 1: tok_g = aitok_load_ctok(vocab_path)
            lm_g := clw_load_model_from_dir_dev(weights_dir, rank, alpha, use_4bit, g_gn)
            if len(adapter_path) > 0: clw_load_adapter_safetensors(&lm_g, adapter_path)
            out_g := cltune_generate_text(&lm_g, &tok_g, prompt, max_tokens, temp, g_gn)
            println(prompt + out_g)
            return 0
        if path_exists(model_path) == 0 or path_exists(vocab_path) == 0:
            println("Error: model or vocab not found")
            return 2
        tok4 := aitok_load_ctok(vocab_path)
        m4 := aimodel_load(model_path)
        out_txt := generate_text(&m4, &tok4, prompt, max_tokens, temp)
        println(prompt + out_txt)
        return 0

    if cmd == "chat":
        if len(weights_dir) > 0 and path_exists(weights_dir + "/config.json") == 1:
            g_ch := gpu_backend_init(use_gpu)
            tok_c := aitok_new(10)
            if path_exists(weights_dir + "/tokenizer.json") == 1: tok_c = aitok_load_json(weights_dir + "/tokenizer.json")
            elif path_exists(vocab_path) == 1: tok_c = aitok_load_ctok(vocab_path)
            lm_c := clw_load_model_from_dir_dev(weights_dir, rank, alpha, use_4bit, g_ch)
            if len(adapter_path) > 0: clw_load_adapter_safetensors(&lm_c, adapter_path)
            println("cluster-ai Interactive HF Chat (type 'exit' to quit)")
            while 1 == 1:
                q_c := ai_trim(input("You> "))
                if q_c == "exit" or q_c == "quit" or len(q_c) == 0: break
                ans_c := cltune_generate_text(&lm_c, &tok_c, "<|im_start|>user\n" + q_c + "<|im_end|>\n<|im_start|>assistant\n", max_tokens, temp, g_ch)
                println("AI> " + ans_c)
            return 0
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
