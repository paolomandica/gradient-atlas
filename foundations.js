// The first six chapters. PyTorch snippets show the relevant operation in isolation.
(() => {
  const course = window.course ||= {};
  const tex = String.raw;
  const lesson = (name, why, body, math, code, pitfall, question, options, answer, feedback, source) =>
    ({ name, why, body, math, code, pitfall, question, options, answer, feedback,
       source: source.startsWith('https:') ? source : 'https://arxiv.org/abs/' + source });
  const llama = '2407.21783', transformer = '1706.03762', switchPaper = '2101.03961';
  const loop = 'https://z.ai/blog/glm-5.4';
  const mean = values => values.reduce((a,b) => a+b, 0) / values.length;
  const softmax = scores => {
    const max = Math.max(...scores);
    const exp = scores.map(s => Math.exp(s - max));
    const sum = exp.reduce((a,b) => a+b, 0);
    return exp.map(x => x / sum);
  };
  const percent = v => (100*v).toFixed(1) + '%';
  const bar = (label, fraction, number) => `<div class="bar"><span>${label}</span><i style="width:${100*fraction}%"></i><b>${number}</b></div>`;
  const tile = (key, value) => `<div class="tile">${key} <strong>${value}</strong></div>`;
  // Each laboratory is isolated, including its initial values and event listeners.
  function sliders(el, inputs, update) {
    el.innerHTML = `<div class="controls">${inputs.map(([name,min,max,value,step=1]) =>
      `<label>${name} <output></output><input type="range" min="${min}" max="${max}" step="${step}" value="${value}"></label>`).join('')}</div>
      <div data-result></div>`;
    const ranges = Array.from(el.querySelectorAll('input'));
    const draw = () => {
      const current = ranges.map(input => {
        input.previousElementSibling.textContent = input.value;
        return Number(input.value);
      });
      el.querySelector('[data-result]').innerHTML = update(...current);
    };
    ranges.forEach(input => input.oninput = draw);
    draw();
  }

  course[1] = {
    intro: 'Follow a single token through a decoder. The model learns a distribution over possibilities. The decoding rule decides which one becomes part of the next prompt.',
    lessons: [
      lesson('Decoder-only Transformers', 'Turn a sequence of integer IDs into a prediction at every position.',
        'Start with “Snow is white”. Each ID retrieves a learned vector of width D. Repeated attention and feed-forward blocks blend information across positions and transform each vector. A final projection maps each position to V scores, one per vocabulary entry. The row after “is” should favor “white”. A decoder-only LM reads its prompt directly, without a separate encoder and cross-attention path.',
        tex`H_0=E[x],\quad H_L=f_L(\dots f_1(H_0)),\quad Z=H_L W_{out}`,
        `# ids [B,T], table [V,D], output weight [V,D]
h = embedding(ids)                 # [B,T,D]
for block in blocks:
    h = block(h)                   # causal blocks
logits = lm_head(norm(h))          # [B,T,V]`,
        'If a vocabulary row moves to a different token ID when you reload a tokenizer, the model silently receives the wrong vectors.',
        'Which axis has one score for every possible next token?', ['Batch B','Vocabulary V','Sequence T'], 1,
        'At a fixed batch item and position, logits[b,t] is a V-element vector.', llama),
      lesson('Causal attention & autoregression', 'Learn from every prefix in one pass without revealing future answers.',
        'Queries compare against keys to choose a weighted average of values. A triangular mask hides keys to the right of each query. During training the real sequence is already known, so all rows can run in parallel. During generation a new sampled ID must be appended before the next prediction. Caching old keys and values saves repeated projection work.',
        tex`P(x)=\prod_t P(x_t\mid x_{<t}),\quad A=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}}+M\right)V`,
        `# q,k,v [B,H,T,d], aligned for a full training sequence
out = torch.nn.functional.scaled_dot_product_attention(
    q, k, v, is_causal=True
)  # [B,H,T,d]`,
        'A cached single query has a different position offset from a full square attention matrix. Verify which keys are visible.',
        'When predicting the third token from the second position, which keys are visible?', ['First and second','Only third','All positions'], 0,
        'The diagonal is allowed. The next token is still hidden.', transformer),
      lesson('Logits, softmax & temperature', 'Control how strongly a decoder prefers high-scoring tokens.',
        'A logit is an unrestricted score. Softmax exponentiates scores and divides by their sum. Adding a constant leaves every probability unchanged. Dividing by temperature below one amplifies differences. At high temperature even unlikely tokens become plausible. Temperature changes sampling without editing the model weights.',
        tex`p_i=\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}},\qquad \frac{p_i}{p_j}=e^{(z_i-z_j)/\tau}`,
        `# logits [B,T,V], temperature > 0
p = (logits[:, -1].float() / temperature).softmax(-1)
next_id = torch.multinomial(p, 1)  # [B,1]`,
        'Use argmax for greedy decoding. Dividing by zero can produce NaNs.',
        'What happens if all scores increase by 20?', ['Sharper probabilities','Uniform probabilities','No change'], 2,
        'The common exponential factor cancels in the ratio.', '1904.09751'),
      lesson('Top-k & nucleus sampling', 'Filter implausible completions before sampling.',
        'Top-k keeps a fixed count of candidates. Nucleus sampling, or top-p, sorts tokens and keeps the smallest leading set whose total mass reaches p. At p = 0.9, a 95% favorite is sufficient by itself. A more ambiguous prompt may require many candidates. Renormalize the remaining mass before sampling.',
        tex`k_p=\min\{k:\textstyle\sum_{j=1}^k p_{(j)}\ge p\}`,
        `# probs [B,V], 0 < cutoff <= 1
s, ids = probs.sort(descending=True)
keep = s.cumsum(-1) - s < cutoff
choice = torch.multinomial(s * keep, 1)
token = ids.gather(-1, choice)  # [B,1]`,
        'Removing the token that crosses the threshold can drop every candidate.',
        'For probabilities [0.6, 0.3, 0.1] and top-p 0.8, how many survive?', ['One','Two','Three'], 1,
        'The first two reach 0.9. The first alone reaches only 0.6.', '1904.09751')
    ],
    lab: {
      title: 'From logits to a prediction',
      description: 'The prompt is “Snow is …” and the observed target is “white”. Move the scores, then cool the distribution. Compare the loss and the direction of each gradient.',
      render(el) {
        const words = ['white', 'cold', 'loud'];
        sliders(el, [['white',-5,5,1,.1],['cold',-5,5,2,.1],['loud',-5,5,-1,.1],['Temperature',.2,3,1,.1]], (a,b,c,t) => {
          const p = softmax([a/t,b/t,c/t]);
          return `<div class="bars">${p.map((v,i) => bar(words[i],v,percent(v))).join('')}</div>
            <div class="tiles">${tile('Target loss',(-Math.log(p[0])).toFixed(3) + ' nats')}${tile('Greedy choice',words[p.indexOf(Math.max(...p))])}</div>
            <p>Gradient of this loss with respect to each original logit</p>
            <div class="tiles">${p.map((v,i) => tile(words[i], ((v-Number(i===0))/t).toFixed(4))).join('')}</div>
            <p class="note">Gradient descent subtracts the gradient. A negative value raises the score. Here temperature scales the training logits for illustration. Standard next-token loss uses 1.</p>`;
        });
      }
    }
  };

  course[2] = {
    intro: 'Training data determines which patterns a model gets to practice. Follow the path from raw pages to deduplicated documents, subword IDs and balanced batches.',
    lessons: [
      lesson('Web crawling & quality filtering','Separate meaningful documents from repeated navigation, boilerplate and noise.',
        'A crawl captures pages, often with duplicate menus, tracking strings and broken text. Extract main content, preserve source metadata, check permissions, filter sensitive information and score quality. Compare retained samples across languages and domains. A filter that favors polished English prose can discard valid code or informal dialects.',
        tex`\mathrm{retention}_g = \frac{\#\text{kept documents in group }g}{\#\text{input documents in group }g}`,
        `# Example audit for N documents, one group at a time
keep = (quality >= threshold) & permission & privacy_ok
mask = group_id == group                 # [N]
retention = keep[mask].float().mean()    # nonempty group`,
        'Quality scores alone cannot establish consent, correctness or privacy.',
        'Which check reveals whether a filter disproportionately removed a language?', ['Total tokens retained','Average file size','Retention per language'],2,
        'Aggregate counts can conceal a near-total loss in a small group.', '2406.17557'),
      lesson('Deduplication & contamination','Keep repetitive text from dominating and protect held-out evaluations.',
        'Exact matching finds identical normalized documents. Near-duplicate search can compare overlapping word sequences called shingles. MinHash approximates set similarity for retrieval at scale. Separately search training data for evaluation examples and answer-bearing passages. A unique document can still contain a leaked test question.',
        tex`J(A,B)=\frac{|A\cap B|}{|A\cup B|}`,
        `# Presence of shingles in two toy documents [S]
a = torch.tensor([1,1,1,0], dtype=torch.bool)
b = torch.tensor([0,1,1,1], dtype=torch.bool)
similarity = (a & b).sum() / (a | b).sum()  # 0.5`,
        'A short shared phrase may be boilerplate. Audit candidate matches before excluding a whole domain.',
        'Does removing identical training documents guarantee a clean test set?', ['Yes','No'],1,
        'A test answer could appear just once, or be paraphrased.', '2107.06499'),
      lesson('Byte pair encoding (BPE)','Represent rare strings without a separate vocabulary entry for every word.',
        'BPE training starts with small units, often bytes, and repeatedly merges a frequent adjacent pair into a new unit. At inference the tokenizer applies the learned merge ranks to new text. A larger vocabulary can shorten sequences while growing embedding and output matrices. The lab uses characters to make merges visible.',
        tex`(a,b)^*=\arg\max_{a,b}\operatorname{count}(a,b),\quad |E|=V D`,
        `# After tokenization into IDs [B,T]
table = torch.nn.Embedding(32000, 512)
vectors = table(ids)              # [B,T,512]
parameters = table.weight.numel() # 16,384,000`,
        'Changing merges after training changes the meaning and frequency of IDs. Preserve the exact tokenizer with the checkpoint.',
        'Which operation happens while learning the BPE vocabulary?', ['Merge frequent neighbors','Predict the next token','Apply attention'],0,
        'The merge table is fitted before LM training and reused during encoding.', '1508.07909'),
      lesson('Data mixtures & synthetic examples','Decide how often the learner encounters each type of problem.',
        'A training recipe can sample sources with explicit weights. With equal-length blocks, a 20% code weight gives roughly one code block in five. A teacher model can generate scarce worked examples. Validate those examples using tests or reviewers, track provenance and compare to real held-out tasks.',
        tex`\mathcal L=\sum_s w_s\,\mathbb E_{x\sim D_s}[\ell(x)],\qquad \sum_s w_s=1`,
        `# Example proportions for web, books, code
w = torch.tensor([0.55, 0.25, 0.20])
sources = torch.multinomial(w, 128, replacement=True)
# Fetch one fixed-length block per source ID.`,
        'Choosing documents uniformly gives longer documents more token weight. Generated answers can also amplify a teacher’s errors.',
        'How many code tokens are expected in 1,000 equal-budget tokens at 20%?', ['20','500','200'],2,
        'The expectation is 0.2 × 1,000. Individual draws vary.', llama)
    ],
    lab: {
      title: 'Train a miniature tokenizer',
      description: 'Type a short corpus and merge one frequent pair at a time. This teaching version starts with Unicode code points, treats spaces as visible symbols and breaks ties by first occurrence.',
      render(el) {
        el.innerHTML = `<label>Training text <input type="text" maxlength="160" style="width:100%;padding:10px;color:var(--ink);background:var(--soft);border:1px solid var(--line);border-radius:8px"></label>
          <div class="controls"><button type="button" class="btn">Merge pair</button><button type="button" class="btn">Undo</button></div>
          <div data-result></div>`;
        const input = el.querySelector('input'), result = el.querySelector('[data-result]');
        const [merge,undo] = el.querySelectorAll('button');
        const history = [];
        const show = s => s.replaceAll(' ','␣');
        function draw() {
          const seq = history.at(-1), counts = new Map();
          for (let i=1;i<seq.length;i++) {
            const key = JSON.stringify(seq.slice(i-1,i+1));
            counts.set(key,(counts.get(key)||0)+1);
          }
          const [key,count] = [...counts].sort((a,b) => b[1]-a[1])[0] || [];
          const [a,b] = key ? JSON.parse(key) : [];
          result.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:4px;margin:12px 0"></div>
            <div class="tiles">${tile('Tokens',seq.length)}${tile('Merges',history.length-1)}</div><p class="note"></p>`;
          for (const token of seq) {
            const chip = document.createElement('span');
            chip.style.cssText = 'background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:3px 6px;max-width:100%;overflow-wrap:anywhere';
            chip.textContent = show(token);
            result.firstChild.append(chip);
          }
          result.querySelector('p').textContent = key ? `Next pair “${show(a)}” + “${show(b)}” · ${count} adjacent matches. Only non-overlapping pairs merge.` : 'Enter more text to form pairs.';
          undo.disabled = history.length === 1;
          merge.disabled = !key;
          merge.onclick = () => {
            const next = [];
            for (let i=0;i<seq.length;i++) {
              if (seq[i] === a && seq[i+1] === b) { next.push(a+b); i++; }
              else next.push(seq[i]);
            }
            history.push(next);
            draw();
          };
        }
        input.oninput = () => { history.length=0; history.push([...input.value]); draw(); };
        undo.onclick = () => { history.pop(); draw(); };
        input.value = 'low lower lowest low lower';
        input.oninput();
      }
    }
  };

  course[3] = {
    intro: 'Most architectural changes target one of three costs. How much work does each token need, how much history must we store, and how many weights must run at once?',
    lessons: [
      lesson('RMSNorm & pre-normalization','Control the scale entering each block as residual updates accumulate.',
        'RMSNorm divides each token vector by its root mean square and learns a gain per feature. It leaves out the mean subtraction in LayerNorm. A pre-norm block normalizes the branch input while preserving a direct path for the residual. This puts the normalization before attention and again before the feed-forward branch.',
        tex`\mathrm{RMSNorm}(x)=g\odot\frac{x}{\sqrt{\epsilon+D^{-1}\sum_i x_i^2}}`,
        `# x [B,T,D], gain [D]
h = x.float()
scale = (h.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
out = (h * scale).to(x.dtype) * gain`,
        'Averaging across T would mix tokens, potentially exposing future inputs.',
        'Which axis supplies the RMS for each token?', ['Features D','Sequence T','Batch B'],0,'Every token is normalized independently.', '1910.07467'),
      lesson('SwiGLU feed-forward layers','Let the content of a token regulate which intermediate features pass through.',
        'Two projections read the same hidden vector. The SiLU activation shapes one into a gate. Its product with the other projection feeds a third matrix that restores the model width. At equal intermediate width this costs more than a two-matrix feed-forward network, so compare architectures at similar parameter budgets.',
        tex`y=W_d\left(\mathrm{SiLU}(W_g x)\odot W_u x\right)`,
        `# x [B,T,D], gate and up produce [B,T,F]
features = torch.nn.functional.silu(gate(x)) * up(x)
out = down(features)  # [B,T,D]`,
        'The SiLU gate can be negative and is unbounded above. It is not a probability.',
        'What combines the gate and value features?', ['Concatenation','Elementwise multiplication','Attention'],1,'Every intermediate feature gets its own factor.', '2002.05202'),
      lesson('Rotary position embeddings (RoPE)','Make attention sensitive to relative distance.',
        'Rotate each pair of query and key coordinates by an angle proportional to its position. The rotation frequencies vary across pairs. Taking a dot product cancels the shared rotation, leaving dependence on the offset. Different coordinate layouts exist, so match the checkpoint’s convention.',
        tex`(R_m q)^\top (R_n k)=q^\top R_{n-m}k`,
        `# x [B,H,T,d], angles [T,d/2], interleaved pairs
a, b = x[..., ::2], x[..., 1::2]
c, s = angles.cos(), angles.sin()
y = torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2)`,
        'Rotations can be evaluated at any index. Accuracy beyond the trained length still needs testing.',
        'Which offsets match for a fixed pair of vectors?', ['1→3 and 1→4','1→3 and 3→1','1→3 and 7→9'],2,'Both pairs have offset +2.', '2104.09864'),
      lesson('GQA & multi-query attention','Shrink the key/value cache during decoding.',
        'Multi-head attention normally stores keys and values per head. Multi-query attention shares one pair of heads across all queries. Grouped-query attention (GQA) uses an intermediate number of key/value heads. With 32 query heads and 8 KV heads, groups of four read the same stored keys and values.',
        tex`\text{cache bytes}=2BLT H_{kv}d\cdot\text{bytes per element}`,
        `# Per layer, k and v [B,8,T,d], q [B,32,T,d]
bytes_per_layer = sum(t.numel()*t.element_size() for t in (k,v))
# Conceptual expansion for attention only
keys = k.repeat_interleave(4, dim=1)`,
        'Materializing expanded keys can erase temporary memory savings. Optimized kernels can read shared heads directly.',
        'Going from 32 to 8 KV heads leaves what fraction of this cache?', ['1/4','1/8','1/2'],0,'Cache size here scales linearly with KV heads.', '2305.13245'),
      lesson('Multi-head latent attention (MLA)','Cache a compressed representation of past tokens.',
        'DeepSeek-V2 compresses each hidden state into a latent vector used to derive content keys and values. A separate positional key supports RoPE. Associativity lets some projections move to the query and output paths, reducing how much state decoding must read from memory.',
        tex`c_t=W_D h_t,\quad q^\top(W_U c_t)=(W_U^\top q)^\top c_t`,
        `# One head, content path only
# q [B,d], up_k.weight [d,r], cache [B,T,r]
latent_q = q @ up_k.weight
scores = torch.einsum('br,btr->bt', latent_q, cache)`,
        'This identity covers content scores only. The positional branch still contributes to attention.',
        'What common object can generate multiple content keys and values?', ['A sampled output','A latent vector','A loss scalar'],1,'The latent captures shared information and can be smaller than a full set of heads.', '2405.04434'),
      lesson('Mixture of experts (MoE)','Increase total feed-forward capacity while running a subset of weights per token.',
        'A learned router scores specialized feed-forward networks called experts. In one common variant, the top k receive the token and their outputs are mixed by normalized weights. Different tokens can choose different paths. Load balancing matters because many assignments to one device can stall the entire batch.',
        tex`S=\operatorname{TopK}(Wx),\quad y=\sum_{e\in S}\frac{e^{s_e}}{\sum_{j\in S}e^{s_j}}f_e(x),\quad s=Wx`,
        `# x [N,D] with N flattened tokens, E experts
scores = router(x)                 # [N,E]
selected, ids = scores.topk(2, -1) # [N,2]
weights = selected.softmax(-1)
loads = torch.bincount(ids.flatten(), minlength=scores.size(-1))`,
        'Sparse activation reduces arithmetic per token. All resident experts still require storage.',
        'How many assignments do 128 tokens produce with top-2 routing?', ['64','128','256'],2,'Each token makes two assignments before capacity limits.', '2405.04434'),
      lesson('Sparse & sliding-window attention','Limit which historical positions require attention work.',
        'A sliding window keeps only the last w positions including the current token. This bounds direct access. Stacked layers can relay older information farther, and some architectures add global connections. Sparse attention selects token pairs. Sparse MoE selects expert networks.',
        tex`\max(0,t-w+1)\le j\le t,\qquad O(Twd)\ \text{score work per head}`,
        `# Dense reference mask [T,T] for testing a sparse kernel
i = torch.arange(T)
age = i[:, None] - i[None, :]
visible = (age >= 0) & (age < window)`,
        'Building a dense mask still costs quadratic memory. Speedups require kernels that skip excluded pairs.',
        'At zero-based t=8 and window=3, which positions are visible?', ['6, 7, 8','5, 6, 7','8, 9, 10'],0,'Causality excludes future tokens and the window includes the current token.', '2310.06825'),
      lesson('Multi-token prediction (MTP)','Ask each prefix to support predictions beyond the immediate next token.',
        'In the independent-head variant, one shared trunk feeds several output heads. The first predicts the next token, the second looks two steps ahead, and so on. The extra losses train the trunk. Other designs condition later predictions on prior future tokens. At inference, auxiliary predictions can serve as drafts for verification.',
        tex`\mathcal L_t=-\sum_{j=1}^k\lambda_j\log p_j(x_{t+j}\mid x_{\le t})`,
        `# h [B,T,D], ids [B,T], T > len(heads)
loss = 0
for j, head in enumerate(heads, 1):
    z = head(h[:, :-j])  # [B,T-j,V]
    loss += torch.nn.functional.cross_entropy(z.transpose(1,2), ids[:, j:])`,
        'Independently sampled future tokens need not form a coherent continuation.',
        'What label trains the second head at position t?', ['Token t','Token t+2','Token t−1'],1,'Each head sees the same prefix but uses a distinct prediction horizon.', '2404.19737'),
      lesson('Loop Transformers','Increase the number of transformations while sharing parameters.',
        'A loop passes hidden states through the same block multiple times. GLM-5.4 reuses a stack of 28 layers across two iterations. The second pass receives updated states so it can compute something different. This internal computation takes place before output sampling and can coexist with explicit reasoning tokens.',
        tex`h^{(0)}=h,\qquad h^{(i+1)}=F_\theta(h^{(i)})`,
        `# Schematic shared stack, h [B,T,D]
for _ in range(2):
    for block in shared_stack:
        h = block(h)`,
        'Reusing weights does not eliminate the cost of the second forward pass.',
        'What stays identical when a stack is reused?', ['Hidden states','Total execution time','Shared weights'],2,'The same parameters process different inputs on the next pass.',loop)
    ],
    lab: {
      title: 'Route tokens through experts',
      description: 'Eight tokens compete for four experts. Bias the router toward expert A and compare top-1 with top-2. The scores are illustrative. No capacity limit or token dropping is applied.',
      render(el) {
        sliders(el,[['Active experts',1,4,2],['Bias toward A',0,5,0,.25]], (k,bias) => {
          const names = ['A','B','C','D'], loads = [0,0,0,0];
          const matrix = ['Read','the','code','and','sum','3','+','5'].map((token,t) => {
            const scores = names.map((_,j) => Math.cos(1.7*(t-j)) + .4*Math.sin(2*t+j) + (j===0 ? bias : 0));
            const chosen = [0,1,2,3].sort((a,b) => scores[b]-scores[a]).slice(0,k);
            const weights = softmax(chosen.map(j => scores[j]));
            chosen.forEach(j => loads[j]++);
            return `<span>${token}</span>` + names.map((name,j) => {
              const w = weights[chosen.indexOf(j)] || 0;
              return `<span style="background:color-mix(in srgb,var(--accent) ${w*24}%, transparent);border:1px solid var(--line);border-radius:5px;text-align:center;padding:4px 0">${w ? (w < .005 ? '&lt;1%' : Math.round(100*w)+'%') : '·'}</span>`;
            }).join('');
          }).join('');
          return `<div style="display:grid;grid-template-columns:repeat(5,1fr);gap:4px;align-items:center;font-size:.85em"><b>Token</b>${names.map(n=>`<b style="text-align:center">${n}</b>`).join('')}${matrix}</div>
            <p>Assignments per expert</p><div class="bars">${loads.map((n,j) => bar(names[j],n/8,n)).join('')}</div>
            <p class="note">Busiest expert receives ${(Math.max(...loads)/mean(loads)).toFixed(2)}× the average load. Even a small routing weight costs a full expert evaluation.</p>`;
        });
      }
    }
  };

  course[4] = {
    intro: 'Pre-training turns unlabeled text into supervision. Shift the tokens, compare each prediction with what actually came next, then adjust billions of parameters by a small amount.',
    lessons: [
      lesson('Causal language modeling','Make a training example from every token transition.',
        'Feed “A small cat sleeps” to a causal decoder. Align logits after “A”, “small” and “cat” with labels “small”, “cat” and “sleeps”. Using the true prefix during training is called teacher forcing. This procedure trains a base model to continue text. An instruction can still look like the start of another question to that model.',
        tex`\mathcal L=-\frac{1}{N}\sum_{t=1}^N\log p_\theta(x_{t+1}\mid x_{\le t})`,
        `# ids [B,T], raw logits [B,T,V], no internal shift
scores = model(ids).logits[:, :-1]
labels = ids[:, 1:].masked_fill(~valid[:, 1:], -100)
loss = torch.nn.functional.cross_entropy(
    scores.transpose(1,2), labels, ignore_index=-100)`,
        'Some model APIs shift labels internally. Double shifting trains prediction two steps ahead.',
        'A five-token unpadded sequence without extra boundary tokens gives how many next-token labels?', ['5','4','6'],1,
        'There are four adjacent pairs. The last row has no target in this sequence.',llama),
      lesson('Cross-entropy & perplexity','Measure how surprising actual target tokens are.',
        'Cross-entropy averages negative log probabilities of observed targets. Perplexity exponentiates that average. A uniform four-token model has perplexity four. To compare checkpoints, accumulate total loss over the same held-out tokens. A shorter final batch should have proportionally less influence.',
        tex`\mathrm{PPL}=\exp\left(-\frac{1}{N}\sum_i\log p_i(y_i)\right)`,
        `# logits [N,V], labels [N], valid tokens only
nll = torch.nn.functional.cross_entropy(
    logits.float(), labels, reduction='sum')
ppl = (nll / labels.numel()).exp()`,
        'Token-level perplexities across different tokenizers can mislead. The units of prediction have changed.',
        'Every target gets probability 0.25. What is perplexity?', ['4','0.25','1'],0,'Exp of minus log 0.25 equals four.', 'https://huggingface.co/docs/transformers/perplexity'),
      lesson('Backpropagation & gradient clipping','Assign a loss signal to parameters throughout the network.',
        'For a single token, the logit gradient is predicted probability minus a one-hot target. Autograd propagates that local correction through earlier operations using the chain rule. If the combined gradient norm is too large, global norm clipping scales all gradients by the same factor before the optimizer reads them.',
        tex`\frac{\partial\ell}{\partial z_j}=p_j-\mathbf1[j=y],\quad g'=g\min\left(1,\frac{c}{\|g\|_2+\epsilon}\right)`,
        `optimizer.zero_grad(set_to_none=True)
loss.backward()                 # scalar -> parameter gradients
norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
optimizer.step()`,
        'Clipping bounds the gradient sent to the optimizer. Adaptive optimizers can still apply differently scaled updates.',
        'A correct target with probability 0.8 has what single-token logit gradient?', ['0.8','0.2','−0.2'],2,'Subtract one for the observed target. Gradient descent consequently raises its logit.',llama),
      lesson('AdamW','Adapt step sizes to each parameter’s gradient history.',
        'Adam tracks exponential averages of gradients and their squares. Bias correction compensates for starting at zero. AdamW applies weight decay separately from this adaptive normalization. A common configuration excludes biases and norm gains from decay by putting them in separate parameter groups.',
        tex`\theta'=(1-\eta\lambda)\theta-\eta\frac{\hat m}{\sqrt{\hat v}+\epsilon}`,
        `# Example hyperparameters only
optimizer = torch.optim.AdamW(
    model.parameters(), lr=3e-4,
    betas=(0.9, 0.95), weight_decay=0.1)
# Each parameter has matching first and second moments.`,
        'An L2 penalty inside the loss passes through the adaptive denominator. Its effect generally differs from decoupled weight decay.',
        'What is decoupled in AdamW?', ['Gradients from data','Weight decay from adaptive gradient normalization','Tokens from positions'],1,
        'The decay acts directly on weights, outside the gradient moments.', '1711.05101'),
      lesson('Warmup & cosine decay','Set the size of updates over the training run.',
        'Warmup raises the learning rate gradually as optimization settles. Cosine decay then reduces it smoothly toward a floor. A late reduction allows smaller refinements. Record both optimizer steps and processed tokens, since changing batch size changes how much data each step represents.',
        tex`\eta(u)=\eta_{min}+\tfrac12(\eta_{max}-\eta_{min})(1+\cos(\pi u)),\quad 0\le u\le1`,
        `import math
# 0 <= step <= total, 0 < warmup < total
u = max(0., (step - warmup) / (total - warmup))
decay = 0.1 + 0.9 * (1 + math.cos(math.pi * u)) / 2
lr = peak * min(1., step / warmup) * decay
for group in optimizer.param_groups:
    group['lr'] = lr`,
        'Advancing the schedule on each microbatch compresses the schedule when gradients are accumulated.',
        'At u = 1, which learning rate does cosine decay reach?', ['The floor','The peak','Twice the peak'],0,
        'Cosine of π is −1. Only the floor remains.',llama),
      lesson('Scaling laws & compute budgets','Balance model size against the number of training tokens.',
        'At a fixed compute budget a larger dense model can see fewer tokens. Chinchilla studied this trade-off empirically by fitting loss against parameters and data. A rough planning rule counts about six operations per dense weight per token for forward and backward passes. Long contexts, sparse models and deployment costs change the trade-off.',
        tex`C\approx6ND,\qquad \mathcal L(N,D)\approx E+A N^{-\alpha}+B D^{-\beta}`,
        `# N parameters, D tokens, C approximate FLOPs
N = 7_000_000_000
C = 4.2e22
tokens = C / (6 * N)  # 1 trillion`,
        'A fitted ratio from one family of runs is not a universal optimum. Confirm assumptions on a smaller sweep.',
        'At fixed C in the dense approximation, doubling N does what to D?', ['Doubles it','Keeps it fixed','Halves it'],2,
        'The product ND stays constant in this approximation.', '2203.15556')
    ],
    lab: {
      title: 'Train a one-logit language model',
      description: 'After one fixed prefix the next token is A with probability 90%, otherwise B. Train one parameter by stochastic gradient descent. Corruption replaces labels with fair coin flips. Each run reuses a fixed random seed.',
      render(el) {
        sliders(el,[['Learning rate',.05,10,1,.05],['Batch size',1,128,16],['Clean labels (%)',0,100,95]], (lr,batch,quality) => {
          let seed = 377;
          const random = () => ((seed = (1664525*seed+1013904223)>>>0)/4294967296);
          const trainTarget = .5 + quality*.004;
          let z = -1;
          const points = [];
          for (let step=0;step<=100;step++) {
            const p = 1/(1+Math.exp(-z));
            const loss = .9*Math.log1p(Math.exp(-z)) + .1*Math.log1p(Math.exp(z));
            points.push({p,loss});
            let a = 0;
            for (let i=0;i<batch;i++) a += Number(random()<trainTarget);
            z -= lr*(p - a/batch);
          }
          const peak = Math.max(1.5,...points.map(d=>d.loss));
          const y = v => 154 - 134*v/peak;
          const path = points.map((d,i)=>[41+3.94*i,y(d.loss)].join(',')).join(' ');
          return `<svg viewBox="0 0 450 196" role="img" aria-label="Clean expected loss over 100 updates" style="width:100%;max-width:760px;display:block;font-size:12px;fill:var(--ink)">
            <path d="M41 20V154H435" fill="none" stroke="var(--muted)"/>
            <text x="0" y="24">${peak.toFixed(2)}</text><text x="20" y="154">0</text>
            <text x="41" y="175">0</text><text x="412" y="175">100</text><text x="206" y="179">Updates</text>
            <path d="M41 ${y(.325083)}H435" stroke="var(--muted)" stroke-dasharray="4 4"/>
            <polyline fill="none" stroke="var(--accent)" stroke-width="2.4" points="${path}"/></svg>
            <div class="tiles">${tile('Final P(A)',percent(points.at(-1).p))}${tile('Clean loss',points.at(-1).loss.toFixed(3))}${tile('Training tokens',batch*100)}</div>
            <p class="note">The dashed line is the lowest possible clean loss, 0.325 nats. The training distribution favors A at ${percent(trainTarget)}. Try a tiny batch with a high learning rate to see unstable updates.</p>`;
        });
      }
    }
  };

  course[5] = {
    intro: 'A single accelerator has limited memory and bandwidth. Start by counting bytes, then decide which operations can run in parallel and where devices need to communicate.',
    lessons: [
      lesson('Mixed precision','Use smaller numbers where they save time and memory, retaining precision for sensitive operations.',
        'FP16 and BF16 both use two bytes. BF16 trades fraction precision for greater exponent range. Mixed precision commonly runs matrix multiplies in low precision and accumulates sensitive quantities in FP32. FP16 training often scales the loss before backpropagation to avoid gradient underflow, then unscales before clipping.',
        tex`\nabla_\theta(S\mathcal L)/S=\nabla_\theta\mathcal L`,
        `# CUDA device with BF16 support, model weights FP32
with torch.autocast('cuda', dtype=torch.bfloat16):
    z = model(ids).logits            # [B,T,V]
loss = torch.nn.functional.cross_entropy(
    z[:, :-1].float().transpose(1,2), ids[:, 1:])
loss.backward()`,
        'Halving activation storage does not halve overall memory. Optimizer moments may stay FP32.',
        'What is the purpose of FP16 loss scaling?', ['Improve tokenization','Reduce small-gradient underflow','Increase context length'],1,'Scaling shifts tiny gradients to representable magnitudes.', '1710.03740'),
      lesson('Gradient accumulation & data parallelism','Build a large effective batch from smaller pieces.',
        'In ordinary data parallel training, each worker processes different examples with a copy of the same model. Gradient averaging combines results. Accumulation adds several local microbatches before a single update. For eight workers, four microbatches and two sequences each, the global batch contains 64 sequences.',
        tex`B_{global}=B_{micro}\times n_{accum}\times n_{data}`,
        `# Equal valid-token counts per microbatch, DDP averages ranks
optimizer.zero_grad(set_to_none=True)
for batch in batches:
    (loss_fn(model, batch) / len(batches)).backward()
optimizer.step()`,
        'For variable-length examples, average by the total number of valid targets across the step. Equal microbatch means can bias the loss.',
        'Which action comes once per accumulated batch?', ['A forward pass','A backward pass','The optimizer update'],2,'Multiple backward passes contribute to the same update.', '2104.04473'),
      lesson('Activation checkpointing','Save memory by recomputing hidden states during backpropagation.',
        'Ordinary autograd keeps intermediate tensors needed for the backward pass. Checkpointing retains selected boundaries and reruns portions of the forward computation when gradients need those tensors. This lets longer sequences fit at a time cost. Separately save durable checkpoints for crash recovery.',
        tex`\text{peak saved states}\sim O(L/s+s)\quad\text{for ideal equal segments of size }s`,
        `from torch.utils.checkpoint import checkpoint
# h [B,T,D], block preserves shape
h = checkpoint(block, h, use_reentrant=False)`,
        'Recomputation must match the original forward pass. Avoid side effects and handle random state consistently.',
        'Which cost usually rises?', ['Computation','Vocabulary size','Learned parameter count'],0,'Reconstructing missing intermediate tensors takes extra forward work.', '1604.06174'),
      lesson('ZeRO & fully sharded data parallelism (FSDP)','Share persistent training state across workers.',
        'ZeRO stage 1 partitions optimizer states. Stage 2 adds gradient partitioning. Stage 3 also shards weights. A fully sharded setup gathers the parameters needed by a module for computation and can release them afterward. A reduce-scatter combines gradients and leaves each rank with its slice.',
        tex`M_{\mathrm{sharded}}\approx (M_{\theta}+M_g+M_{opt})/n_{data}`,
        `# Idealized persistent-state estimate, decimal GB
P = 7_000_000_000
ranks = 8
# 2 bytes weight, 2 gradient, 4 master, 8 moments
gb_per_rank = P * (2+2+4+8) / ranks / 1e9`,
        'A full layer may briefly exist on each device. Gather buffers, activations and allocator overhead matter at peak.',
        'What new object does ZeRO stage 3 partition compared with stage 2?', ['Examples','Model parameters','Vocabulary labels'],1,'Stage 2 already shards gradients and optimizer state.', '1910.02054'),
      lesson('Tensor & pipeline parallelism','Distribute work inside a layer or across consecutive layer ranges.',
        'Tensor parallelism can split the columns of a weight matrix and compute different output features on different devices. Pipeline parallelism puts successive groups of layers on successive devices and streams microbatches through them. Empty schedule slots during startup and drain are called bubbles.',
        tex`X[W_1\;W_2]=[XW_1\;XW_2]`,
        `# Single-device illustration of two tensor-parallel ranks
# x [B,T,D], w [D,F]
w1, w2 = w.chunk(2, dim=1)
out = torch.cat([x @ w1, x @ w2], dim=-1)  # [B,T,F]`,
        'Tensor parallelism may require frequent collectives. Too few microbatches can leave pipeline stages idle.',
        'GPU 0 runs layers 1–8 and GPU 1 runs layers 9–16. Which strategy is this?', ['Data parallelism','Tensor parallelism','Pipeline parallelism'],2,'The partition boundary lies between consecutive layers.', '2104.04473'),
      lesson('Expert parallelism','Give different devices ownership of different MoE experts.',
        'After routing, send token states to the devices responsible for the selected experts. Each device batches its local expert computations. A second communication phase returns the results to the original token positions. Efficient implementations overlap communication with computation where possible.',
        tex`\text{dispatched elements}=Nkd\quad\text{before padding, including local assignments}`,
        `# Expert IDs [N,k], contiguous placement, E divisible by ranks
owners = ids // (E // ranks)
counts = torch.bincount(owners.flatten(), minlength=ranks)
# All-to-all dispatch uses per-destination split sizes.`,
        'Balanced expert counts do not guarantee balanced network traffic. Watch both routing and device placement.',
        'Why might one device be overloaded?', ['Many tokens select its experts','Every expert has an equal size','All tokens have the same width'],0,'The router determines the actual batch of each expert.',switchPaper)
    ],
    lab: {
      title: 'What fits on one accelerator?',
      description: 'Budget persistent training state under four sharding strategies. Assume 2-byte weights, 2-byte gradients, an FP32 master copy and two FP32 Adam moments. Units are decimal GB.',
      render(el) {
        sliders(el,[['Parameters (billions)',1,80,7],['Data-parallel ranks',1,32,8],['Device GB',16,192,80,8]], (p,n,capacity) => {
          const estimates = [16*p,p*(4+12/n),p*(2+14/n),16*p/n];
          const labels = ['Replicated','ZeRO 1','ZeRO 2','ZeRO 3'];
          return `<div class="bars">${estimates.map((v,i)=>bar(labels[i],v/estimates[0],v.toFixed(1)+' GB')).join('')}</div>
            <p class="note">${estimates.some(v=>v<capacity) ? 'Below the device budget for persistent state alone · '+labels.filter((_,i)=>estimates[i]<capacity).join(', ') : 'Every strategy uses at least the device budget.'} Leave room for activations, temporary copies and communication.</p>`;
        });
      }
    }
  };

  course[6] = {
    intro: 'A base model can continue learning from raw sequences before supervised instruction training. “Mid-training” is a flexible name for this transition. Its boundaries vary across model families.',
    lessons: [
      lesson('Continued pre-training & domain adaptation','Specialize an existing checkpoint using unlabeled domain text.',
        'A general model might assign low probability to terms from scientific papers. Continue the same next-token objective on papers and mix in general text to rehearse broader skills. Track losses on independently held-out domain and general sets. Improvements on one can accompany regressions on the other.',
        tex`\mathcal L_{mix}=\alpha\mathcal L_{domain}+(1-\alpha)\mathcal L_{general}`,
        `# Per-token mean losses on separate batches
domain = loss_fn(model, domain_batch)
general = loss_fn(model, replay_batch)
loss = alpha * domain + (1 - alpha) * general
loss.backward()`,
        'Lower domain training loss can reflect memorization. Split by source or document family before fitting.',
        'Which result suggests forgetting?', ['Both held-out losses fall','General loss rises while domain loss falls','Only training speed rises'],1,
        'Specialization is helping one distribution while hurting the other.', '2004.10964'),
      lesson('Curriculum learning & annealing','Change what the model studies as the training run progresses.',
        'A curriculum schedules data difficulty, source weights or sequence lengths. For example, later batches may contain more high-quality code and math. Learning-rate annealing changes update size and can happen alongside a data change. Compare against a run with the same total tokens per source in shuffled order to isolate the effect of ordering.',
        tex`w(t)=(1-u)w_{start}+u w_{end},\quad u=t/T`,
        `# Illustrative general/code/math weights for step in [0,T]
start = torch.tensor([.8,.1,.1])
end = torch.tensor([.4,.3,.3])
weights = torch.lerp(start, end, step / T)
source = torch.multinomial(weights, 1)`,
        'Changing both data and learning rate in one experiment makes the cause of an improvement ambiguous.',
        'Which baseline tests ordering most directly?', ['Same examples shuffled','Double the token budget','A larger model'],0,
        'Shuffling changes time order while controlling total exposure.',llama),
      lesson('Context extension & positional interpolation','Adapt a short-context checkpoint to longer inputs.',
        'Positional interpolation compresses new positions into a range familiar from pre-training. A fourfold extension maps position 12,000 to 3,000. This also reduces separation between nearby positions. YaRN treats different frequency bands differently. Use long-sequence training and test retrieval at multiple depths alongside short-context performance.',
        tex`s=L_{new}/L_{old},\qquad \phi_{p,j}=\frac{p}{s}\omega_j`,
        `# Uniform interpolation, not the full YaRN algorithm
positions = torch.arange(new_length, device=inv_freq.device)
angles = torch.outer(positions.float() / scale, inv_freq)
# [new_length, rotary_dim // 2]`,
        'A large enough memory allocation only establishes that the input fits. Check whether distant information actually influences the answer.',
        'What happens to adjacent position spacing with uniform 4× extension?', ['It doubles','It stays unchanged','It becomes a quarter as large'],2,
        'All position differences are divided by the same scaling factor.', '2306.15595'),
      lesson('Reasoning data & verified traces','Expose the model to intermediate steps that connect problems to answers.',
        'Worked examples can come from textbooks, humans or sampled model solutions. Run executable checks when available, inspect reasoning quality, and sample diverse correct approaches. Full-sequence language modeling can include both problem and solution. In supervised fine-tuning, the prompt is often excluded from the target loss. Similar text can serve either objective.',
        tex`\mathcal D_{keep}=\{(x,r,y):V(x,y)=1\}`,
        `# verified [N] from an external checker, ids [N,T]
accepted = ids[verified]
if accepted.size(0):
    loss = full_sequence_loss(model, accepted)`,
        'A correct final value can come from invalid intermediate steps. Outcome verification leaves that gap.',
        'Which check directly tests intermediate reasoning?', ['Increasing temperature','Validating individual steps','Counting tokens'],1,
        'A process check examines the path as well as the final answer.', '2501.12948')
    ],
    lab: {
      title: 'Specialization versus retention',
      description: 'One ambiguous prefix has different meanings in two domains. The general corpus continues with token A 20% of the time and the specialist corpus 90%. Fit one shared prediction and compare both losses.',
      render(el) {
        sliders(el,[['Specialist mix (%)',0,100,80],['Update steps',0,200,30]], (share,steps) => {
          const target = .2 + .7*share/100;
          let z = Math.log(.2/.8);
          for (let i=0;i<steps;i++) z -= .5*(1/(1+Math.exp(-z))-target);
          const p = 1/(1+Math.exp(-z));
          const loss = (q,prob) => -q*Math.log(prob)-(1-q)*Math.log(1-prob);
          const rows = [['General',.2],['Specialist',.9]].map(([label,q]) => {
            const before = loss(q,.2), after = loss(q,p);
            return `<p>${label} loss · lower is better</p><div class="bars">${bar('Before',before/2,before.toFixed(3))}${bar('After',after/2,after.toFixed(3))}</div>`;
          });
          return `<div class="tiles">${tile('Current P(A)',percent(p))}${tile('Mixture target',percent(target))}</div>${rows.join('')}
            <p class="note">Loss in nats. The learner cannot distinguish the two domains from this prefix. Try adding general replay by reducing the specialist share. A real model may use richer context to separate the two meanings.</p>`;
        });
      }
    }
  };
})();
