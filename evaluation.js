(() => {
  const lesson = (name, why, body, math, code, pitfall, question, options, answer, feedback, id) =>
    ({name, why, body, math, code, pitfall, question, options, answer, feedback,
      source: 'https://arxiv.org/abs/' + id});
  const tex = String.raw;
  window.course[13] = {
    intro: 'How much of a score comes from the model, and how much comes from the way you test or serve it? Keep the checkpoint fixed and vary the experiment.',
    lessons: [
      lesson('Benchmarks & contamination',
        'A model that memorized the test questions can score well without learning how to solve new ones.',
        '<p>Separate training, development and test sets. Tune prompts and decoding on development examples. Before training, check for duplicates and near-duplicates across splits, including solutions hidden in web text. Keep a test set sealed for the final comparison.</p><p>Fix the prompt template, tools, token budget, scoring rule and model version. Report counts alongside percentages. Compare accuracy across the full test set and a clean subset. A gap invites investigation because those subsets may also differ in difficulty.</p>',
        tex`\mathrm{accuracy}(S)=\frac{1}{|S|}\sum_{i\in S}\mathbf{1}[\hat y_i=y_i]`,
        `# Class predictions, gold labels and overlap flags: [N]
correct = (pred == gold).float()
clean = ~overlap.bool()
print(correct.mean(), clean.sum())
if clean.any():
    print(correct[clean].mean())`,
        'Exact string matching can miss a paraphrased solution. A clean overlap check cannot guarantee an unseen test set.',
        'Where should you select the best prompt template?',
        ['On the final test set', 'On a separate development split', 'On examples copied from the answer key'], 1,
        'Repeated choices based on test scores can leak information into the evaluation procedure.', '2407.21783'),

      lesson('Pass@k',
        'If you can afford several attempts, how often does at least one of them succeed?',
        '<p>Generate n independent attempts per task under a fixed sampling policy and count the c that pass a verifier. Among all size-k subsets, the failures draw exclusively from the n − c unsuccessful attempts. Subtract their fraction from one, then average the result across tasks.</p><p>With two passing attempts out of five, only three of the ten possible pairs fail. Estimated pass@2 is 70%. Try this in the lab.</p>',
        tex`\widehat{\mathrm{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}},\quad 1\le k\le n`,
        `# passed: [tasks, n], boolean test outcomes
n = passed.size(1)
assert 1 <= k <= n
c = passed.sum(1, keepdim=True)
remaining = n - torch.arange(k, device=c.device)
miss = (1 - c / remaining).clamp_min(0)
score = (1 - miss.prod(1)).mean()`,
        'Pass@k counts whether a correct answer exists among the candidates. Selecting that answer at deployment requires another mechanism.',
        'Exactly one of four attempts passes. What is estimated pass@2?',
        ['25%', '50%', '100%'], 1,
        'Three of the six possible pairs include the single correct attempt.', '2107.03374'),

      lesson('Sampling & top-p',
        'A fixed model can give different answers when you change how the next token is selected.',
        '<p>Temperature rescales logits before softmax. At low positive temperature, a small lead becomes a strong preference. At high temperature, alternatives gain probability. Greedy decoding takes the largest logit directly.</p><p>Nucleus sampling sorts tokens by probability, keeps the smallest prefix reaching mass p, then samples from that prefix. Unlike top-k, which fixes the number of eligible tokens, this adapts the count to the distribution.</p>',
        tex`q_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\qquad m=\min\{r:\sum_{i=1}^{r}q_{(i)}\ge p\}`,
        `# logits: [batch, vocab], T > 0, 0 < p <= 1
q, ids = (logits / T).softmax(-1).sort(descending=True)
keep = q.cumsum(-1) - q < p
rank = torch.multinomial(q * keep, 1)
token = ids.gather(-1, rank)  # [batch, 1]`,
        'Keep the token that crosses the threshold. Removing it can leave an empty candidate set.',
        'Probabilities are 0.6, 0.3 and 0.1. How many tokens survive top-p at 0.8?',
        ['One', 'Three', 'Two'], 2,
        'The first token gives 0.6. Adding the second brings cumulative mass to 0.9.', '1904.09751'),

      lesson('Test-time scaling',
        'An additional inference budget can buy several independent solutions to a difficult question.',
        '<p>Self-consistency samples multiple reasoning paths, extracts a normalized final answer from each and returns the most frequent answer. The paths can disagree about intermediate steps while converging on the same result.</p><p>Compare a vote with a verifier that ranks the candidates. Track generated tokens, latency and accuracy together. Three short answers may cost less than one long one.</p>',
        tex`\hat a=\underset{a}{\arg\max}\sum_{j=1}^k\mathbf{1}[a_j=a]`,
        `# Normalized answer IDs: [tasks, samples]
# Break ties by choosing the smallest ID.
votes = F.one_hot(answers.long()).sum(dim=1)
prediction = votes.argmax(-1)`,
        'Repeated systematic errors can easily win a vote, even when one candidate is correct.',
        'The correct answer is B. Samples give A, A, B. What happens?',
        ['Pass@3 succeeds but voting fails', 'Both succeed', 'Both fail'], 0,
        'The set contains B, while the plurality supports A.', '2203.11171'),

      lesson('KV cache',
        'During autoregressive decoding, causal masking ensures a new token cannot change earlier token representations.',
        '<p>Prefill processes the prompt and stores each layer’s keys and values. At each decoding step the model appends one new key and value per KV head. A new query can attend to the entire stored prefix.</p><p>For a conventional cache, multiply batch size B, layer count L, cached tokens S, KV heads H, head width d and bytes per element b. The factor of two covers keys and values. Grouped-query attention saves space by sharing a KV head across queries.</p>',
        tex`M_{\mathrm{KV}}=2 B L S H_{\mathrm{KV}} d b\quad\text{bytes}`,
        `# One layer, single-token decode, equal query and KV head counts
# k, v: [B,H,S,d]    q, new_k, new_v: [B,H,1,d]
k = torch.cat([k, new_k], dim=2)
v = torch.cat([v, new_v], dim=2)
out = F.scaled_dot_product_attention(q, k, v)`,
        'Repeated concatenation copies memory. Serving systems usually allocate cache storage in advance or manage it in blocks.',
        'What doubles cache storage with everything else fixed?',
        ['Halving the KV head count', 'Doubling the cached sequence length', 'Doubling sampling temperature'], 1,
        'Each token adds a fixed number of stored key and value elements in this cache.', '2309.06180'),

      lesson('Quantization',
        'Compressing weight values into fewer bits can reduce the memory required to load a checkpoint.',
        '<p>Start with a simple symmetric quantizer. Divide by a scale, round and clip to a representable integer. Multiply by the scale when reconstructing. A large outlier can force a coarse scale for the entire tensor, so separate groups often get separate scales.</p><p>Compare this simple baseline with GPTQ, which uses calibration inputs and approximate second-order information to limit the error in layer outputs. Re-evaluate the compressed model on the same tasks and hardware.</p>',
        tex`\hat w=s\cdot\mathrm{clip}\left(\mathrm{round}(w/s),-127,127\right)`,
        `# Per-row symmetric int8 example. W: [out, in]
w = W.float()
s = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
q = (w / s).round().clamp(-127, 127).to(torch.int8)
reconstructed = q.float() * s
mse = (w - reconstructed).square().mean()`,
        'Weight compression alone leaves the KV cache untouched. Actual latency also depends on the available hardware kernels.',
        'Moving weights from 16 to 4 bits ideally reduces raw weight bytes by what factor?',
        ['2×', '16×', '4×'], 2,
        'Sixteen divided by four is four. Scale metadata and other tensors add overhead.', '2210.17323')
    ],
    lab: {
      title: 'What does another attempt buy you?',
      description: 'Toggle the verifier result for each of five attempts. Draw k distinct attempts from this pool and compare the chance of including a solution with the memory cost of serving them in parallel.',
      render(el) {
        const passed = [true, false, true, false, false];
        el.innerHTML = `<div class="actions">${passed.map(() => '<button class="btn"></button>').join('')}</div>
          <div class="controls"><label>Attempts (k) <output></output><input type="range" min="1" max="5" value="2"></label>
          <label>Tokens per attempt <output></output><input type="range" min="512" max="8192" step="512" value="2048"></label></div>
          <div class="bars"></div><div class="tiles" aria-live="polite"></div>
          <p>Illustrative KV memory for separate full caches with 32 layers, 8 KV heads, head width 128 and two bytes per element. Excludes weights, other buffers and prefix sharing.</p>`;
        const controls = [...el.querySelectorAll('input')];
        const buttons = [...el.querySelectorAll('button')];
        function update() {
          buttons.forEach((b,i) => {
            b.textContent = (i+1) + (passed[i] ? ' ✓ Pass' : ' × Fail');
            b.setAttribute('aria-pressed', String(passed[i]));
          });
          controls.forEach(c => c.previousElementSibling.textContent = c.value);
          const [k,s] = controls.map(c => Number(c.value));
          const c = passed.filter(Boolean).length;
          let miss = 1;
          const chances = passed.map((_,i) => {
            miss *= Math.max(0, 1-c/(5-i));
            return Math.round(100*(1-miss));
          });
          el.querySelector('.bars').innerHTML = chances.map((p,i) =>
            `<div class="bar"><span>${i+1===k?'▸ ':''}Pass@${i+1}</span><i style="width:${p}%"></i><b>${p}%</b></div>`).join('');
          el.querySelector('.tiles').innerHTML =
            `<div class="tile">Pass@${k} <strong>${chances[k-1]}%</strong></div><div class="tile">KV cache <strong>${k*s/8} MiB</strong></div>`;
        }
        buttons.forEach((b,i) => b.onclick = () => { passed[i] = !passed[i]; update(); });
        controls.forEach(c => c.oninput = update);
        update();
      }
    }
  };
})();
