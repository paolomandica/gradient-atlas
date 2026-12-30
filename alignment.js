/* Chapters 7–12. Code samples assume torch and torch.nn.functional as F. */
(() => {
  const chapters = window.course;
  const tex = String.raw;
  function lesson(name, id, why, body, math, code, pitfall, question, choices, answer, feedback) {
    return { name, why, body, math, code, pitfall, question, options: choices.split('|'), answer, feedback,
      source: id.startsWith('http') ? id : 'https://arxiv.org/abs/' + id };
  }
  const sft = '2203.02155', r1 = '2501.12948', ppo = '1707.06347', grpo = '2402.03300', rloo = '2402.14740';
  const avg = a => a.reduce((x,y) => x+y,0)/a.length;
  const sigmoid = z => 1/(1+Math.exp(-z));
  const fmt = n => Number(n).toFixed(3);
  const signed = n => (n>0?'+':'')+fmt(n);
  const bars = rows => '<div class="bars">'+rows.map(([label, amount, text, color]) =>
    `<div class="bar"><span>${label}</span><i style="width:${100*Math.max(0, Math.min(1, amount))}%;background:${color || 'var(--accent)'};transition:width .24s"></i><b>${text ?? fmt(amount)}</b></div>`).join('')+'</div>';
  const coral = '#cb613f';
  const tiles = pairs => '<div class="tiles">'+pairs.map(([label, value]) => `<div class="tile"><small>${label}</small><div style="font-size:1.28em;font-variant-numeric:tabular-nums"><strong>${value}</strong></div></div>`).join('')+'</div>';
  const note = t => '<p class="note">'+t+'</p>';
  const button = (label, action) => `<button type="button" class="btn" data-act="${action}">${label}</button>`;
  function controls(el, fields, update) {
    el.innerHTML = '<div class="controls">'+fields.map(([name, label, value, min, max, step]) =>
      `<label>${label} ${Array.isArray(min)
      ? '<select name="'+name+'">'+min.map((v,i)=>`<option value="${i}" ${i===value?'selected':''}>${v}</option>`).join('')+'</select>'
      : `<output>${value}</output><input name="${name}" type="range" min="${min}" max="${max}" step="${step}" value="${value}">`}</label>`).join('')+'</div><div data-chart></div>';
    const draw = () => {
      const state = {};
      el.querySelectorAll('.controls [name]').forEach(x => {
        state[x.name] = +x.value;
        if(x.tagName==='INPUT') x.previousElementSibling.textContent = x.value;
      });
      update(state, el.querySelector('[data-chart]'));
    };
    el.querySelector('.controls').oninput = draw;
    draw();
    return draw;
  }
  function lab(title, description, panels) {
    return { title, description, render(el) {
      const keys = Object.keys(panels);
      el.innerHTML = `<div style="display:flex;flex-wrap:wrap;gap:.45rem;margin:1em 0">${keys.length>1 ? keys.map((k,i)=>button(k,i)).join(''):''}</div><div data-panel></div>`;
      let current = 0;
      const show = () => {
        el.firstElementChild.querySelectorAll('[data-act]').forEach(btn=>{
          const selected = btn.dataset.act===String(current);
          btn.style.boxShadow = selected?'0 0 0 2px var(--accent)':'';
          btn.setAttribute('aria-pressed',String(selected));
          btn.onclick = () => {current=+btn.dataset.act; show();};
        });
        const panel = el.querySelector('[data-panel]');
        panel.innerHTML='';
        panels[keys[current]](panel);
      };
      show();
    }};
  }

  chapters[7] = {
    intro: 'A base model completes text. To teach it the conventions of an assistant, show it conversations and choose exactly which tokens should teach it to respond.',
    lessons: [
      lesson('Instruction tuning & full fine-tuning',sft,
        'A question in a pre-training document might be followed by another question. Demonstrations teach the behavior you want instead.',
        'Collect prompts that resemble real requests. Write or curate strong answers, including examples of asking for missing information. Train by teacher forcing: given the correct prefix, predict each next answer token. In full fine-tuning every model parameter can receive gradients. Track held-out instruction following and previous skills as the model adapts.',
        tex`\mathcal L_{\rm SFT}=-\frac1N\sum_{t\,\in\,\text{targets}}\log p_\theta(y_t\mid x,y_{<t})`,
        `# Train all weights. labels: [B,T], ignored positions = -100
model.requires_grad_(True)
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
logits = model(ids).logits  # [B,T,V]
loss = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:])
opt.zero_grad()
loss.backward()
opt.step()`,
        'A random split can put near-identical prompt templates into training and evaluation. Split by task family when measuring transfer.',
        'What is the previous answer token during teacher forcing?', 'A sampled token|The demonstration token|The highest logit', 1,'Training provides the correct prefix. At inference the model must cope with its own mistakes.'),
      lesson('Chat templates & multi-turn masking','https://huggingface.co/docs/transformers/chat_templating',
        'The model reads a flat stream of tokens. A template marks who spoke, while a mask marks what to imitate.',
        'Serialize roles and end-of-turn markers using the tokenizer’s chat template. For assistant-only training, retain assistant content and its stop marker as targets. Include the user tokens in attention context. Train on all assistant turns or just the final one if earlier answers are untrusted.',
        tex`\mathcal L=\frac{\sum_t m_t\ell_t}{\sum_t m_t},\qquad m_t\in\{0,1\}`,
        `# ids, is_answer, valid: [B,T]. Shift exactly once.
targets = ids.masked_fill(~(is_answer & valid), -100)
assert (targets[:, 1:] != -100).any()
loss = F.cross_entropy(logits[:, :-1].transpose(1,2), targets[:, 1:])`,
        'Masking every token gives an undefined mean. An attention mask and a loss mask solve different problems.',
        'Can an ignored user token affect answer logits?', 'Yes, through attention|No, it is deleted',0,'Only its direct prediction loss is removed.'),
      lesson('LoRA · low-rank adaptation','2106.09685',
        'Can a small trainable correction steer a large frozen projection?',
        'Keep the original weight W fixed. Project inputs into r dimensions with A and back with B. Initialize B at zero so training starts at the original function. The low rank constrains each update while retaining the full pretrained map. Common targets include attention and feed-forward projections.',
        tex`W'=W+\frac{\alpha}{r}BA,\quad A\in\mathbb R^{r\times d_{in}},\quad B\in\mathbb R^{d_{out}\times r}`,
        `# x: [B,T,d_in], W: [d_out,d_in]
A = torch.nn.Parameter(torch.randn(r, d_in) * 0.01)
B = torch.nn.Parameter(torch.zeros(d_out, r))
y = F.linear(x, W.detach()) + (alpha/r) * F.linear(F.linear(x, A), B)`,
        'A frozen backbone still needs activation memory. The fraction of tunable weights is not the fraction of total memory used.',
        'If B starts at zero, what is the initial update?', 'Random|Full rank|Zero',2,'The product BA vanishes even with random A.'),
      lesson('QLoRA · quantized fine-tuning','2305.14314',
        'When frozen weights dominate memory, store them in fewer bits.',
        'QLoRA stores a frozen base in blockwise 4-bit NormalFloat (NF4), with an option to quantize the scale constants too. Kernels reconstruct weights for computation at higher precision. Gradients propagate through the operation into adapters. Paged optimizers help handle memory spikes.',
        tex`y=\operatorname{dequant}(Q_4(W))x+sBAx`,
        `# Conceptual lookup for one block, codes: [N] in 0..15
W_block = nf4_table[codes.long()] * scale
# For a layer, reconstruct blocks inside the kernel.
y = F.linear(x, W_dequant) + s * ((x @ A.T) @ B.T)`,
        'Unpacking an entire model into dense weights at once forfeits the storage advantage. Quantization also changes the base function slightly.',
        'Which parameters get ordinary optimizer updates in QLoRA?', 'The adapter factors|The 4-bit base codes',0,'The optimizer updates higher precision adapters.')
    ],
    lab:lab('Choose what learns','Toggle target tokens, then explore how rank limits the size of an adapter.',{
      'Response mask'(el){
        const tokens=['User','2','+','2','?','Assistant','4','<end>'], losses=[0,2.1,1.3,1.8,.4,.3,.2,.1];
        const mask=[false,false,false,false,false,false,true,true];
        el.innerHTML='<p>Illustrative tokens · select any predictable token to include its loss. The first token supplies context.</p><div style="display:flex;flex-wrap:wrap;gap:.4em"></div><section></section>';
        const draw=()=>{
          const n=mask.filter(Boolean).length, total=losses.reduce((s,l,i)=>s+l*mask[i],0);
          el.querySelectorAll('button').forEach((b,i)=>{
            b.setAttribute('aria-pressed',String(mask[i]));
            b.style.background=mask[i]?'var(--accent)':'var(--soft)';
            b.style.color=mask[i]?'white':'var(--ink)';
          });
          el.querySelector('section').innerHTML=tiles([['Targets',n+' / 7'],['Summed loss',fmt(total)],['Mean loss',n?fmt(total/n):'Undefined']])+note(!n?'Skip this empty training example.':mask.slice(0,6).some(Boolean)?'The model is learning parts of the prompt or template too.':'Assistant-only targets. Keep the end marker to teach stopping.');
        };
        tokens.forEach((token,i)=>{
          const b=document.createElement('button'); b.className='btn'; b.disabled=!i;
          b.textContent=token+(i?' · '+losses[i]:'');
          b.onclick=()=>{mask[i]=!mask[i];draw();};
          el.querySelector('div').append(b);
        });
        draw();
      },
      'LoRA rank'(el){
        controls(el,[['r','Rank',8,1,128,1],['d','Projection width',1,[256,1024,4096]]],({r,d},out)=>{
          const w=[256,1024,4096][d], n=2*w*r;
          out.innerHTML=`<p>Input (${w}) → A (${r} × ${w}) → B (${w} × ${r}) → add to frozen output</p>`+
          bars([['Full',1,(w*w).toLocaleString()],['Adapter',n/(w*w),n.toLocaleString()]])+note((200*r/w).toFixed(2)+'% as many trainable parameters for this projection. Doubling rank doubles adapter size.');
        });
      }
    })
  };

  chapters[8]={
    intro:'Two plausible answers can have very different quality. A preference tells us which direction to move, even when nobody can supply an ideal answer.',
    lessons:[
      lesson('RLHF & Bradley–Terry reward models',sft,
        'Humans can compare answers faster than they can score every token. Learn a scalar score from those comparisons.',
        'Sample two answers to the same prompt. A rater selects a winner. Fit a reward model whose score difference predicts that choice. In classic reinforcement learning from human feedback (RLHF), a policy samples new responses and an optimizer such as PPO uses this learned reward, often alongside a penalty for drifting from a reference.',
        tex`P(w\succ l\mid x)=\sigma(r_w-r_l),\quad \mathcal L=-\log P(w\succ l\mid x)`,
        `# Scores: [B] per set of answers
margin = reward_w - reward_l
loss = -F.logsigmoid(margin).mean()`,
        'A reward model can learn shortcuts such as verbosity. Check whether people still prefer answers with higher predicted reward.',
        'Add 10 to both scores. What changes?', 'Win probability rises|Win probability falls|Nothing in this pairwise loss',2,'The common offset cancels in the difference.'),
      lesson('RLAIF · AI feedback','2212.08073',
        'A rubric and a model judge can scale comparison collection.',
        'In Constitutional AI, a model critiques and revises responses using written principles. A later phase uses AI preferences to train a preference model for RL. Inspect disagreements with human labels, swap answer order and check performance separately across task types.',
        tex`\hat p_A=\tfrac12[P(A\mid A,B)+P(A\mid B,A)]`,
        `# Audit order effects. Both tensors: [B], P(first answer wins).
p_a = (first_ab + 1 - first_ba) / 2
order_gap = (first_ab - (1 - first_ba)).abs().mean()`,
        'Swapping answer order helps detect position bias. Shared factual mistakes can persist in both orders.',
        'Which component does RLAIF describe?', 'Source of feedback|A specific clipping rule',0,'Different policy optimizers can consume AI-derived rewards.'),
      lesson('DPO · direct preference optimization','2305.18290',
        'Fit the preferred direction directly using a frozen reference and labeled pairs.',
        'Take the log probability of each full answer under the trainable policy and subtract its log probability under the reference. Call this change d. A logistic loss encourages a larger change for the winner than for the loser. In the derivation β controls KL regularization. Here it also scales the logistic margin.',
        tex`d_y=\log\frac{\pi_\theta(y|x)}{\pi_{ref}(y|x)},\quad L=-\log\sigma(\beta(d_w-d_l))`,
        `# Sum log probabilities over answer tokens first. Shapes [B].
dw = logp_win - ref_win.detach()
dl = logp_lose - ref_lose.detach()
loss = -F.logsigmoid(beta * (dw - dl)).mean()`,
        'Both answers can become less likely if the rejected one falls faster. Monitor absolute chosen log likelihood too.',
        'What is the loss when policy and reference coincide?', '0|ln 2|1',1,'Both changes are zero and the preference probability is one half.'),
      lesson('IPO · identity preference optimization','2310.12036',
        'A separable dataset lets a classifier keep increasing the margin. IPO gives the margin a finite target.',
        'Using the same log-ratio changes d as DPO, fit the chosen-minus-rejected gap to a fixed target by squared error. Increasing the gap past the target now incurs loss. The regularization strength τ must be positive.',
        tex`L=(d_w-d_l-1/(2\tau))^2`,
        `# Per-pair log-ratio changes: [B]
loss = (dw - dl - 0.5/tau).square().mean()`,
        'Sequence sums and token means imply different margin scales. Match hyperparameters to the implementation.',
        'What happens above the target margin?', 'The loss grows|The loss stays zero',0,'Squared error penalizes overshooting.'),
      lesson('KTO · unpaired judgments','2402.01306',
        'A thumbs-up may arrive without any alternative answer.',
        'Kahneman–Tversky Optimization compares a scaled log ratio to a reference point derived from KL. For desirable examples, reward gains above that point. For undesirable examples, reverse the sign. Use class weights to balance feedback. Here z is the detached KL estimate before scaling.',
        tex`L=\lambda_y\,[1-\sigma(s_y\beta(d_y-z))],\quad s_y\in\{-1,1\}`,
        `# Labels: [B] Boolean, z: scalar estimated KL
sign = torch.where(good, 1., -1.)
loss = (weight * torch.sigmoid(-sign * beta * (d - z.detach()))).mean()`,
        'A thumbs-down might reflect the prompt or user mood. Audit label noise and imbalance.',
        'What data can KTO use directly?', 'Only ranked lists|Individually labeled answers',1,'Each response can carry its own desirability label.'),
      lesson('ORPO · odds ratio preference optimization','2403.07691',
        'Combine imitation and preference learning in a single reference-free objective.',
        'Compute p by exponentiating each answer’s mean token log probability. Compare log odds of chosen and rejected answers, then add a chosen-answer language modeling term. The imitation term provides direct pressure to increase chosen likelihood.',
        tex`L=-\log p_w-\lambda\log\sigma\left(\log\frac{p_w}{1-p_w}-\log\frac{p_l}{1-p_l}\right)`,
        `# Mean log probabilities [B], strictly negative
def odds(logp):
    return logp - torch.log(-torch.expm1(logp))
loss = (-win - lam * F.logsigmoid(odds(win)-odds(lose))).mean()`,
        'A geometric mean token probability is different from the probability of the entire answer.',
        'Which term explicitly imitates the chosen example?', 'Negative log likelihood|Reference KL',0,'The chosen NLL is the supervised component.'),
      lesson('SimPO · reference-free margin','2405.14734',
        'Use per-token likelihood as the implicit score, with a desired separation.',
        'Average log probabilities across each answer. Subtract the loser’s mean from the winner’s, scale by β and subtract a positive margin γ. Optimize this adjusted logit with a logistic loss. There is no frozen model pass.',
        tex`L=-\log\sigma(\beta(\bar\ell_w-\bar\ell_l)-\gamma)`,
        `# Token log probabilities and masks: [B,T]
def avg_lp(lp, mask):
    return (lp*mask).sum(-1) / mask.sum(-1)
loss = -F.logsigmoid(beta*(avg_lp(w,mw)-avg_lp(l,ml))-gamma).mean()`,
        'Removing the reference saves compute but also removes a direct comparison to the initial behavior.',
        'For fixed scores, increasing γ makes the target…','Easier|Harder',1,'It reduces the adjusted logit.')
    ],
    lab: lab('Turn preferences into gradients','Compare a learned score with a direct policy objective. All examples use one prompt.',{
      'Reward model'(el){
        let diff=0;
        el.innerHTML='<p><b>Explain gravity to a child.</b></p>'+button('A · A pull between things','a')+' '+button('B · Spacetime curvature','b')+'<section></section>';
        const draw=()=>{const p=sigmoid(diff);el.querySelector('section').innerHTML=bars([['A wins',p],['B wins',1-p,fmt(1-p),coral]])+note('Score gap A − B = '+signed(diff)+'. Click a preferred explanation to take one gradient step on the gap. Repeating the same vote gives smaller updates.');};
        el.querySelectorAll('button').forEach(b=>b.onclick=()=>{diff+=(b.dataset.act==='a'?1:0)-sigmoid(diff);draw();});
        draw();
      },
      'DPO margin'(el){
        controls(el,[['w','Chosen log p',-3,-10,-1,.1],['l','Rejected log p',-5,-10,-1,.1],['b','β',.5,.1,2,.1]],({w,l,b},out)=>{
          const z=b*(w-l), p=sigmoid(z);
          out.innerHTML='<p>Frozen reference log p = −4 for both. Adjust the policy log probabilities.</p>'+bars([['Chosen',p],['Rejected',1-p,fmt(1-p),coral]])+tiles([['Margin βΔ',fmt(z)],['Loss',fmt(-Math.log(p))],['∂L / ∂ chosen log p',signed(b*(p-1))]])+note('These bars predict a pairwise preference. A negative chosen derivative encourages higher chosen log probability under gradient descent.');
        });
      }
    })
  };

  chapters[9]={
    intro:'Imagine a tutor who only checks your final answer. Try several solutions, score them and make successful choices more likely. This feedback loop is the starting point for reinforcement learning.',
    lessons:[
      lesson('Policies, actions & trajectories',rloo,
        'A language model defines a policy: a probability distribution over the next action given what it has seen.',
        'For text, the state is the prompt plus generated prefix. An action is a sampled token. Append it to form the next state. A trajectory records these choices until a stop token or length limit. A reward can arrive at any step. Holding the environment fixed, the policy contributes one probability factor per sampled action.',
        tex`\pi_\theta(y|x)=\prod_{t=1}^T\pi_\theta(y_t|x,y_{<t})`,
        `# Next-token logits [B,V]
policy = torch.distributions.Categorical(logits=logits)
action = policy.sample()              # [B]
logp = policy.log_prob(action)        # [B]`,
        'A greedy decoder may never explore a solution that the model initially ranks second.',
        'After one token is generated, what changes immediately?', 'The policy weights|The state prefix',1,'Weights change later during optimization. The rollout grows one token at a time.'),
      lesson('Returns & credit assignment','1506.02438',
        'When a final test passes, which earlier actions deserve credit?',
        'A return adds future rewards from the current step. Discount γ reduces the influence of distant rewards. A terminal score with γ = 1 gives every generated token the same return. This provides a learning signal even without step labels, but gives accidental choices credit too.',
        tex`G_t=r_t+\gamma G_{t+1},\quad G_{T+1}=0`,
        `# rewards [B,T], terminal rewards included, zero padding
returns = torch.zeros_like(rewards)
g = torch.zeros_like(rewards[:, 0])
for t in reversed(range(rewards.size(1))):
    g = rewards[:, t] + gamma*g
    returns[:, t] = g`,
        'A small discount can nearly erase a terminal reward after hundreds of tokens. A timeout may need a value estimate instead of a terminal zero.',
        'With rewards [0,0,1] and γ = 0.5, what is the first return?', '0.25|0.5|1',0,'The final reward crosses two steps, each multiplying by 0.5.'),
      lesson('REINFORCE · policy gradients',rloo,
        'The score can come from an external program. Only the probability of choosing the action needs a gradient.',
        'For each sampled action, multiply its log probability by the observed return. Maximize that surrogate, treating the return as fixed. In expectation a baseline depending only on the state cancels because the probabilities sum to one. Subtracting a good baseline reduces noise and turns below-average rewards into negative signals.',
        tex`\nabla J=\mathbb E\left[\sum_t(G_t-b(s_t))\nabla\log\pi_\theta(a_t|s_t)\right]`,
        `# Selected log probabilities, returns, valid action mask: [B,T]
adv = (returns - baseline).detach()
loss = -(logp * adv * mask).sum(-1).mean()`,
        'Use samples drawn under the policy being differentiated for this basic estimator. Reusing stale rollouts requires additional care.',
        'A solution scores 0.6 against a baseline of 0.8. What is its advantage?', '+0.6|+0.2|−0.2',2,'A positive raw score can still fall short of expectations.'),
      lesson('Actor–critic & GAE','1506.02438',
        'A critic predicts the return from a prefix, supplying a context-sensitive baseline to the actor.',
        'Subtract the current value estimate from reward plus discounted next value. This temporal difference error measures surprise. Generalized advantage estimation (GAE) accumulates future errors with decay γλ. Smaller λ puts more trust in the critic. Fit the critic to detached return targets.',
        tex`\delta_t=r_t+\gamma V_{t+1}-V_t,\quad A_t=\delta_t+\gamma\lambda A_{t+1}`,
        `# v: [B,T+1], rewards and continue_mask: [B,T]
a = torch.zeros_like(rewards)
g = 0
for t in reversed(range(rewards.size(1))):
    c = gamma * continue_mask[:,t]
    delta = rewards[:,t] + c*v[:,t+1] - v[:,t]
    g = delta + c*lam*g
    a[:,t] = g.detach()
target = (a + v[:,:-1]).detach()`,
        'A value model predicts expected future return. A reward model evaluates behavior. A biased critic can mislead short-horizon estimates.',
        'What remains at λ = 0?', 'One-step temporal difference|No advantage signal',0,'Only the current residual remains.'),
      lesson('PPO · proximal policy optimization',ppo,
        'After collecting expensive samples, take several small optimization steps while limiting the incentive to move too far.',
        'Divide the current probability of the sampled token by its probability under the rollout policy. For positive advantage, gains flatten above 1 + ε. For negative advantage they flatten below 1 − ε. The minimum keeps the worse surrogate in each case. In LLM alignment, an additional KL cost often anchors behavior to a separate frozen reference.',
        tex`s(\rho,A)=\min(\rho A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)A)`,
        `# Token quantities [B,T]; actor component only
ratio = (logp - rollout_logp.detach()).exp()
a = advantage.detach()
obj = torch.minimum(ratio*a, ratio.clamp(1-eps,1+eps)*a)
loss = -obj[mask.bool()].mean()`,
        'The clipping objective does not enforce a hard bound on the actual ratio. Other tokens can still move shared weights.',
        'At A = −1, ε = 0.2, which ratio gives a flat surrogate?', '1.5|1.0|0.6',2,'Lowering the ratio below 0.8 brings no further surrogate benefit.'),
      lesson('KL divergence & entropy',grpo,
        'A policy that discovers one high-scoring answer can stop exploring. Track both how varied its choices are and how far it has drifted.',
        'At a fixed prefix, entropy H measures uncertainty over next tokens. KL divergence D compares the current probabilities p to reference probabilities q, giving greater weight to tokens p actually uses. A reward objective can subtract β times KL to discourage drift. This can preserve a useful starting policy even when that policy already has low entropy. The equations use natural logs, so values are in nats.',
        tex`H(p)=-\sum_a p_a\log p_a,\qquad D_{KL}(p\Vert q)=\sum_a p_a\log\frac{p_a}{q_a}`,
        `# Exact categorical statistics. Logits: [B,T,V]
lp = logits.float().log_softmax(-1)
lq = ref_logits.detach().float().log_softmax(-1)
entropy = -(lp.exp() * lp).sum(-1)
kl = (lp.exp() * (lp-lq)).sum(-1)  # [B,T]`,
        'A sampled log ratio may be negative even though exact KL is nonnegative. Report the estimator, its sampling distribution and token mask.',
        'If both distributions are uniform over four tokens, what is KL?', 'ln 4|0|1',1,'Identical policies have zero divergence. Their entropy here is ln 4.')
    ],
    lab:lab('From feedback to an update','Follow one action from the rollout into the loss. Compare an unclipped gradient step with PPO’s clipped objective.',{
      'Policy gradient'(el){
        let z=0;
        el.innerHTML='<p><b>1 · Sample</b> a route → <b>2 · Score</b> it → <b>3 · Update</b> the policy</p><div></div><section></section>';
        const panel=el.querySelector('div');
        let action=1;
        const draw=controls(panel,[['reward','Reward',1,-1,1,.1],['base','Baseline',0,-1,1,.1],['rate','Step size',.8,.1,2,.1]],({reward,base,rate},out)=>{
          const p=sigmoid(z), delta=rate*(reward-base)*(action-p), next=sigmoid(z+delta);
          out.innerHTML=bars([['P(A) now',p],['P(A) next',next]])+
            tiles([['Sample',action?'A':'B'],['Advantage',signed(reward-base)],['Δ logit A',signed(delta)]])+
            button('Sample again','sample')+' '+button('Apply & resample','train')+
            note('A binary policy with logit z for A and 0 for B. Δz = step size × advantage × (indicator of A − P(A)). Rewarding B lowers P(A).');
          out.querySelectorAll('button').forEach(b=>b.onclick=()=>{if(b.dataset.act==='train')z+=delta;action=+(Math.random()<sigmoid(z));draw();out.querySelector('[data-act='+b.dataset.act+']').focus({preventScroll:true});});
        });
      },
      'PPO clipping'(el){
        controls(el,[['r','Probability ratio',1.4,0,2,.01],['a','Advantage',1,-1,1,.1],['e','Clip ε',.2,.01,.5,.01]],({r,a,e},out)=>{
          const fn=x=>Math.min(x*a,Math.max(1-e,Math.min(x,1+e))*a);
          const x=v=>35+210*v,y=v=>115-48*v;
          const path=[0,1-e,1+e,2].map(v=>x(v)+','+y(fn(v))).join(' ');
          out.innerHTML=`<svg viewBox="0 0 490 245" role="img" aria-label="Clipped policy objective against likelihood ratio" style="width:100%;max-height:300px">
            <rect x="${x(1-e)}" y="12" width="${420*e}" height="205" fill="var(--accent)" opacity=".10"/>
            <path d="M35 10V217 M35 115H455" fill="none" stroke="var(--muted)"/>
            <path d="M35 115L455 ${y(2*a)}" stroke="${coral}" stroke-width="2" stroke-dasharray="4 4"/>
            <polyline points="${path}" fill="none" stroke="var(--accent)" stroke-width="4"/>
            <circle cx="${x(r)}" cy="${y(fn(r))}" r="6" fill="${coral}"/>
            <g font-size="12" fill="var(--ink)"><text x="8" y="24">+2</text><text x="8" y="120">0</text><text x="8" y="214">−2</text><text x="33" y="238">0</text><text x="217" y="238">ratio = 1</text><text x="451" y="238">2</text></g></svg>`+
          tiles([['Raw ρA',signed(r*a)],['Clipped objective',signed(fn(r))]])+note('Dashed extension = unclipped objective. The shaded band marks 1 ± ε. '+(fn(r)<r*a?'The selected point lies on the plateau.':'The raw objective is active here.'));
        });
      },
      'KL & entropy'(el){
        controls(el,[['p','Policy P(A)',.8,.01,.99,.01],['q','Reference P(A)',.4,.01,.99,.01],['beta','KL weight',.5,0,2,.05]],({p,q,beta},out)=>{
          const kl=p*Math.log(p/q)+(1-p)*Math.log((1-p)/(1-q));
          const entropy=-p*Math.log(p)-(1-p)*Math.log(1-p);
          out.innerHTML='<p>Two choices. A earns 1 and B earns 0, so expected reward equals P(A). Adjust the reference and watch the penalty.</p>'+
            bars([['Policy A',p],['Ref A',q,fmt(q),coral]])+
            tiles([['Entropy',fmt(entropy)],['KL',fmt(kl)],['Reward − β KL',fmt(p-beta*kl)]])+
            note('Set both probabilities equal for zero KL. Then move them together toward 0.99. The policy becomes more predictable even when it stays close to the reference.');
        });
      }
    })
  };

  chapters[10]={
    intro:'Generate several solutions to one prompt. Compare them with each other, decide how much each token counts, then constrain the update. These are three separate design choices.',
    lessons:[
      lesson('GRPO · group relative policy optimization',grpo,
        'Replace a learned value baseline with a comparison among answers to the same question.',
        'Sample G responses from a frozen rollout policy. For outcome supervision, center rewards within each prompt and divide by their standard deviation. Assign each token its answer’s advantage. Apply the PPO-style clipped surrogate s to token probability ratios, average within each response, then across responses. DeepSeekMath also includes a KL penalty that discourages drifting away from a fixed reference policy. D is estimated using the reference-to-current probability ratio u as u − log u − 1. This example uses population standard deviation.',
        tex`A_i=\frac{r_i-\bar r}{\sigma_r+\epsilon},\quad J=\frac1G\sum_i\frac1{T_i}\sum_t[s(\rho_{it},A_i)-\beta D_{it}]`,
        `# Rewards [B,G]; log probabilities and mask [B,G,T]
a = (r-r.mean(1,True))/(r.std(1,correction=0,keepdim=True)+1e-8)
ratio = (lp-old.detach()).exp()
adv = a.detach().unsqueeze(-1)
s = torch.minimum(ratio*adv, ratio.clamp(.8,1.2)*adv)
log_u = ref.detach() - lp
kl = log_u.exp() - log_u - 1  # sampled estimator
loss = -(((s-beta*kl)*mask).sum(-1)/mask.sum(-1)).mean()`,
        'When all scores tie, the reward gradient vanishes. KL can still move the policy. Keep the rollout snapshot and reference distinct.',
        'What happens if all four answers score 1?', 'All advantages are 1|All advantages are 0|The worst is negative',1,'A perfect group contains no relative reward difference.'),
      lesson('RLOO · leave-one-out baseline',rloo,
        'Estimate a baseline using the other answers only.',
        'Sample independent responses for each prompt. Subtract the average reward of the other G − 1 responses from each answer’s return. The baseline excludes the current sample, preserving independence conditional on the prompt. Treat each completion as a single action with summed token log probability.',
        tex`A_i=r_i-\frac{\sum_{j\ne i} r_j}{G-1}=\frac{G}{G-1}(r_i-\bar r)`,
        `# Returns [B,G], selected log probabilities [B,G,T], G > 1
baseline = (r.sum(1,True)-r)/(r.size(1)-1)
loss = -((r-baseline).detach()*(lp*mask).sum(-1)).mean()`,
        'The baseline is undefined for a single response. Correlated sampling can break the independence argument.',
        'For scores [1,0], what is the winner’s advantage?', '1|0.5|0',0,'Its only peer scored zero.'),
      lesson('Dr. GRPO · normalization bias','2503.20783',
        'Two normalizers change which prompts and tokens carry the most weight.',
        'Dividing by each answer length gives individual tokens in short answers larger weight. Dividing by group spread amplifies small reward differences. Dr. GRPO removes standard-deviation scaling and replaces per-response length divisors with a fixed constant L, such as a maximum generation length.',
        tex`A_i=r_i-\bar r,\qquad J=\frac{1}{GL}\sum_{i,t}s(\rho_{it},A_i)`,
        `# r [B,G], surrogate s and mask [B,G,T]
adv = (r - r.mean(1,True)).detach()
# Recompute the clipped surrogate with adv.
loss = -(s*mask).sum(-1).mean()/max_length`,
        'A fixed denominator changes the scale of updates. A fair comparison monitors actual gradient norms.',
        'Which tokens receive equal normalization weight?', 'Only tokens of equally long answers|All valid tokens in a batch',1,'Every valid term uses the same fixed divisor.'),
      lesson('DAPO · asymmetric clipping & sampling','2503.14476',
        'Long rollouts waste compute when every sampled solution gets the same grade.',
        'DAPO resamples to fill the batch with informative groups, sets a larger upper clipping allowance to encourage exploration, aggregates over all valid tokens and shapes rewards near the length limit. These choices target different problems. A soft overlong penalty discourages excessive length before truncation.',
        tex`\rho'=\operatorname{clip}(\rho,1-\epsilon_{lo},1+\epsilon_{hi}),\quad J=\frac{\sum_{i,t}\min(\rho A_i,\rho' A_i)}{\sum_i T_i}`,
        `# ratio, mask [B,G,T], a [B,G,1] after group filtering
c = ratio.clamp(1-eps_low,1+eps_high)
obj = torch.minimum(ratio*a,c*a)
loss = -(obj*mask).sum()/mask.sum()`,
        'Dynamic sampling can cost many extra generations when few groups have mixed outcomes. Track total generated tokens.',
        'Which change retains only mixed-success groups for binary rewards?', 'Clip-higher|Dynamic sampling|Token averaging',1,'The sampler checks accuracy before admitting the group.'),
      lesson('GSPO · group sequence policy optimization','2507.18071',
        'A long response can contain sharp token-level likelihood changes even when its overall score is stable.',
        'Compute one geometric mean likelihood ratio across the answer and clip that scalar. A single clipping decision then applies to the whole sequence. This couples contributions across positions and changes the natural size of the clipping range.',
        tex`\rho_i=\exp\left(\frac1{T_i}\sum_t\log\frac{\pi_\theta(y_{it}|s_{it})}{\pi_{old}(y_{it}|s_{it})}\right)`,
        `# log probabilities and mask [B,G,T], a [B,G]
ratio = (((lp-old)*mask).sum(-1)/mask.sum(-1)).exp()
loss = -torch.minimum(ratio*a,ratio.clamp(1-eps,1+eps)*a).mean()`,
        'A geometric mean ratio can hide large opposing changes. Retune clipping when changing the unit of optimization.',
        'For ratios 2 and 0.5, what is the GSPO ratio?', '1.25|2|1',2,'The geometric mean is the square root of their product.'),
      lesson('REINFORCE++ · global normalization','2501.03262',
        'A global batch can supply a scale even when individual prompts lack reward variation.',
        'One key idea is to standardize returns over the training batch. A reward can include a per-token KL cost and a terminal outcome. Combine normalized returns with a clipped policy update without fitting a critic. The code isolates the whitening step.',
        tex`\hat A_t=\frac{G_t-\mu_{batch}}{\sigma_{batch}+\epsilon}`,
        `# Returns and valid-token mask [B,T]
g = returns[mask.bool()].float()
a = (g-g.mean())/(g.std(correction=0)+1e-8)`,
        'Distributed workers must combine statistics for true global normalization. Batch composition can affect the signal.',
        'What distinguishes global whitening from within-prompt whitening?', 'The statistics span prompts|Rewards must be binary',0,'Batch statistics can reflect prompt difficulty as well as action quality.'),
      lesson('SAO · single-rollout asynchronous optimization','2607.07508',
        'Use one attempt per prompt so that fast tasks can contribute while a long task is still running.',
        'Imagine four coding tasks finishing minutes apart. Waiting for several answers to each prompt can leave the learner using stale data. SAO collects individual trajectories asynchronously and trains a value model to supply a baseline. Each sampled token carries its log probability from the rollout engine. If the current policy assigns a very different probability, SAO masks that token on either side of the ratio interval. The example isolates this mask.',
        tex`r_t=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\rm rollout}(a_t\mid s_t)},\quad m_t=\mathbf 1[1-\epsilon_l\le r_t\le 1+\epsilon_h]`,
        `# Selected-token log probabilities and padding mask [B,T]
ratio = (logp - rollout_logp.detach()).exp()
keep = mask.bool() & (ratio >= 1-low) & (ratio <= 1+high)
# Inspect the fraction of generated tokens still usable
fraction = keep.sum() / mask.sum().clamp_min(1)`,
        'One rollout per prompt can still mean many prompts per training batch. A stale rollout may lose most of its tokens to the mask.',
        'If a token ratio is 0.6 and the allowed range is [0.8, 1.2], what happens for a positive advantage?',
        'Keep the original gradient|Mask the token|Double its weight',1,'SAO masks both tails regardless of the advantage sign.')
    ],
    lab:lab('One prompt, many trajectories','What is 17 × 24? Change the grades or sample another group. Compare objectives on identical simulated trajectories.',{
      'Group simulator': groupLab,
      'SAO token mask'(el){
        controls(el,[['lag','Policy shift',.3,-1,1,.05],['eps','Allowed deviation',.2,.01,.6,.01]],({lag,eps},out)=>{
          const ratios=[-.8,.2,.6,-.3,1,-1,.1,.4].map(x=>Math.exp(x*lag))
          const keep=r=>Math.abs(r-1)<=eps+1e-10
          out.innerHTML='<p>One trajectory with eight sampled tokens. Each token has a different illustrative change in log probability. Compare each ratio to ['+fmt(1-eps)+', '+fmt(1+eps)+'].</p>'+
            bars(ratios.map((r,i)=>['Token '+(i+1),r/3,fmt(r)+(keep(r)?' keep':' mask'),keep(r)?'var(--accent)':coral]))+
            note(ratios.filter(keep).length+' of 8 tokens contribute. At zero shift the current and rollout policies match on the sampled tokens.')
        })
      }
    })
  };
  function groupLab(el){
    const labels=['GRPO','Dr. GRPO','DAPO','GSPO','RLOO'];
    const lengths=[4,8,2,6,6,2,8,4];
    const answers=[408,398,408,418,408,388,408,428];
    const reward=answers.map(a=>+(a===408));
    const total = a => a.reduce((x,y)=>x+y,0);
    const draw=controls(el, [
      ['method','Objective',0,labels],['g','Group size',4,2,8,1],['temp','Temperature',1,.2,2,.1],
      ['shift','Policy logit shift',0,-1,1,.05],['lr','Step size',.8,.1,3,.1],
      ['low','Clip below',.2,.01,.5,.01],['high','Clip above',.2,.01,.5,.01],['beta','KL weight',0,0,1,.05]
    ],({method:m,g,temp,shift,lr,low,high,beta},out)=>{
      const r=reward.slice(0,g),mean=avg(r),sd=Math.sqrt(avg(r.map(x=>(x-mean)**2)));
      const nTokens=total(lengths.slice(0,g));
      const prob=sigmoid(.6/temp);
      let clipped=0;
      const rows=r.map((score,i)=>{
        const a=(score-mean)*(m===4?g/(g-1):m===1?1:1/(sd+1e-8));
        const n=lengths[i];
        const tokens=Array.from({length:n},(_,t)=>{
          const z=t%2?.4:-.6;
          const old=sigmoid(z), p=sigmoid(z+shift);
          return {old,p,rho:p/old,z:z+shift};
        });
        const geo=Math.exp(avg(tokens.map(t=>Math.log(t.rho))));
        const denom=m===1?g*8:m===2?nTokens:m===4?g:g*n;
        const changes=tokens.map(({z,p,rho})=>{
          const ratio=m===3?geo:rho;
          const stop=m!==4 && ((a>0&&ratio>1+high)||(a<0&&ratio<1-low));
          if(stop) clipped++;
          // Derivative of k3 = ref/p - log(ref/p) - 1 for the sampled action.
          const klGrad=(1-.45/p)*(1-p);
          const grad=((stop?0:a*(m===4?1:ratio))*(1-p)-beta*klGrad)/denom;
          return sigmoid(z+lr*grad)-p;
        });
        const delta=avg(changes);
        return `<div style="padding:.85rem 0;border-top:1px solid var(--line)">
          <div style="display:flex;align-items:center;gap:.45em;flex-wrap:wrap">
            <strong>${String.fromCharCode(65+i)} · ${answers[i]}</strong>
            <label>Reward <select aria-label="Reward ${i+1}" data-grade="${i}">${[0,.5,1].map(x=>`<option ${x===score?'selected':''}>${x}</option>`).join('')}</select></label>
            <label>Tokens <select aria-label="Length ${i+1}" data-length="${i}">${[2,4,6,8].map(x=>`<option ${x===n?'selected':''}>${x}</option>`).join('')}</select></label>
            <small>Δp ${signed(100*delta)} pp</small>
          </div>
          <div style="display:flex;gap:.6em;align-items:center;margin-top:.5em">
            <small style="flex:0 0 6em">A = ${signed(a)}</small>
            <div style="flex:1;background:var(--soft);height:14px;position:relative">
              <div style="position:absolute;left:50%;height:100%;border-left:1px solid var(--muted)"></div>
              <div data-advantage style="transform-origin:${a<0?'right':'left'};position:absolute;left:${50+Math.min(0,a)*16}%;width:${16*Math.abs(a)}%;height:100%;background:${a<0?coral:'var(--accent)'}"></div>
            </div>
          </div>
        </div>`;
      }).join('');
      out.innerHTML= `<h3>1 · Sample and grade</h3>${button('Sample new group','roll')}`+
        `<p>Illustrative answer sampler · P(correct) = ${fmt(prob)}. Temperature affects the next sample. Edit grades to simulate partial credit or a faulty verifier.</p>`+
        rows+'<h3>2 · Compare rewards</h3>'+tiles([['Mean',fmt(mean)],['Population SD',fmt(sd)],['Clipped tokens',clipped+' / '+nTokens]])+
        note(sd===0?'All grades tie. Only a separate KL term can change the update.'+(m===2?' DAPO would resample this group.':''):'Bars show advantages around zero. Green encourages the sampled answer and orange suppresses it, before clipping and KL.')+
        '<h3>3 · Inspect the update</h3>'+bars([-.6,.4].map((z,i)=>{
          const ratio=sigmoid(z+shift)/sigmoid(z);
          return ['Ratio '+(i+1),ratio/2,fmt(ratio)];
        }))+note([
          'GRPO · standardize grades and average token objectives within each answer.',
          'Dr. GRPO · subtract the mean, then divide token sums by a fixed capacity of 8 per response.',
          'DAPO · weight all tokens equally. Try clip above 0.28 and below 0.20. Length shaping and automatic resampling are omitted.',
          'GSPO · each answer uses the geometric mean of the two ratios for one shared clipping decision.',
          'RLOO · subtract the other answers’ mean, sum across tokens and skip clipping. Set shift to zero for on-policy samples.'
        ][m])+
        '<details style="background:white"><summary>How the toy calculation works</summary><p>Each position has an independent binary logit. The selected token’s old logits alternate −0.6 and +0.4. Shift controls the difference between current and old logits. Ratios show current probability divided by old probability. Δp averages the change in sampled-token probability in percentage points after one gradient-ascent step. Each token contributes (advantage × active ratio) × (1 − p) before normalization. Clipped terms contribute zero. RLOO uses 1 for the ratio. An optional common sampled KL penalty uses reference probability 0.45. This isolates objective differences without a shared neural network.</p></details>';
      if(!matchMedia('(prefers-reduced-motion: reduce)').matches)
        out.querySelectorAll('[data-advantage]').forEach(bar=>bar.animate([{transform:'scaleX(0)'},{transform:'scaleX(1)'}],{duration:280,easing:'ease-out'}))
      out.querySelector('[data-act="roll"]').onclick=()=>{
        for(let i=0;i<g;i++){reward[i]=+(Math.random()<prob);answers[i]=reward[i]?408:[398,418,428][i%3];}
        draw();out.querySelector('[data-act="roll"]').focus({preventScroll:true});
      };
      out.querySelectorAll('select').forEach(s=>s.onchange=()=>{
        const idx=s.dataset.grade ?? s.dataset.length;
        const key=s.hasAttribute('data-grade')?'grade':'length';
        (key==='grade'?reward:lengths)[idx]=+s.value;
        draw();out.querySelector('[data-'+key+'="'+idx+'"]').focus({preventScroll:true});
      });
    });
  }

  chapters[11]={
    intro:'A reasoning model can try several routes, call tools and check its result. The learning signal depends on what the environment can actually measure.',
    lessons:[
      lesson('RLVR · verifiable rewards','2411.15124',
        'Some answers can be checked directly by a verifier. An arithmetic answer can be compared with a known target.',
        'Sample a solution, extract the final answer and run a deterministic check. Feed this score into an optimizer such as GRPO. For more complex tasks a checker might execute tests in an isolated environment. Checkers give cheap feedback but their coverage defines the incentive.',
        tex`r(x,y)=\mathbf 1[\operatorname{verify}(x,y)=\mathrm{true}]`,
        `# Parsed integer predictions, valid and targets: [B,G]
reward = (valid & (pred == target)).float()
success = reward.mean(dim=1)`,
        'A correct final result can hide broken logic. Evaluate on new cases and inspect unusually successful outputs.',
        'Can the same verifier be used with PPO and GRPO?', 'Yes|No',0,'The verifier supplies rewards. The optimizer turns them into updates.'),
      lesson('Outcome & process supervision','2305.20050',
        'A wrong final answer can follow several correct steps. Process feedback identifies where the reasoning failed.',
        'An outcome model predicts final correctness. A process reward model assigns scores at intermediate steps using step labels. One can use the minimum step score to rank candidates when a single bad step invalidates a proof. This is a conservative aggregation choice. A learned judge may still accept plausible errors.',
        tex`S_{\min}(y)=\min_{t\,\in\,\mathrm{steps}}P(\mathrm{valid}_t\mid x,y_{\le t})`,
        `# Scores, labels and mask [B,S], one entry per reasoning step
loss = F.binary_cross_entropy_with_logits(
    scores[valid], labels[valid].float())
quality = scores.sigmoid().masked_fill(~valid,1).amin(-1)`,
        'Adding step scores can reward verbose solutions. Taking a minimum can penalize long answers with more opportunities for false negatives.',
        'Which supervision can localize the first invalid step?', 'Final exact match|Step-level labels',1,'A final bit does not identify the step that went wrong.'),
      lesson('Reasoning traces & cold starts',r1,
        'Should a model first imitate worked examples or immediately explore with rewards?',
        'DeepSeek-R1-Zero started reasoning RL from a base model without an initial SFT stage. DeepSeek-R1 added cold-start examples before reasoning RL and later curated new SFT data with rejection sampling, followed by additional RL. These routes illustrate how training stages can repeat. Evaluate answer quality separately from readability.',
        tex`\mathrm{acceptance}=\frac{\#\,\text{retained traces}}{\#\,\text{sampled traces}}`,
        `# Example curation filter for candidate traces [B,G]
keep = correct & readable & format_ok
acceptance = keep.float().mean()
train_traces = tokens[keep]  # [N_kept,T]`,
        'A fluent trace can rationalize a lucky guess. Independently validate the conclusion and key steps.',
        'Which model skipped initial SFT before reasoning RL?', 'R1-Zero|R1',0,'R1 introduced cold-start demonstrations.'),
      lesson('Tool use & long-horizon agent RL','https://z.ai/blog/glm-5.3',
        'An agent can act on its environment, observe the result and change course.',
        'A model might request a calculator, read its result and compose an answer. Include observations in context but apply policy gradients only to model-generated actions. Across long tasks, terminal rewards are sparse. Use reproducible environment resets, held-out tasks and separate cost metrics. Z.ai describes realistic task environments in its GLM-5.3 report.',
        tex`J=\mathbb E[R_{\rm success}-c\,N_{\rm calls}]`,
        `# lp, agent_mask [B,T]; terminal score and calls [B]
r = success.float() - cost * calls
loss = -(r.detach() * (lp * agent_mask).sum(-1)).mean()`,
        'A high tool penalty can discourage necessary checks. Keep budget violations and success visible as separate metrics.',
        'Who produced the calculator output?', 'The policy|The environment',1,'It informs the next action without becoming a sampled policy token.')
    ],
    lab:lab('Audit a verifier','Inspect three candidate solutions to 17 × 24. The traces have hand-labeled steps.',{
      'Reward audit'(el){
        controls(el,[['w','Weight on final correctness',.7,0,1,.05],['cost','Cost per tool call',.1,0,1,.05]],({w,cost},out)=>{
          const traces=[
            ['A · 17 × 20 = 340 → 17 × 4 = 68 → calculator checks 408',1,1,1],
            ['B · 17 × 20 = 330 → 17 × 4 = 78 → answer 408',1,0,0],
            ['C · 17 × 20 = 340 → 17 × 4 = 68 → answer 418',0,2/3,0]
          ];
          const scores=traces.map(([,f,p,c])=>w*f+(1-w)*p-cost*c);
          out.innerHTML=traces.map(([s,f,p,c])=>`<p><b>${s}</b><br>Outcome ${f} · valid steps ${fmt(p)} · calls ${c}</p>`).join('')+
            bars(scores.map((v,i)=>[String.fromCharCode(65+i),Math.abs(v),signed(v),v<0?coral:null]))+
            note('Reward = weighted average of outcome and valid-step fraction, minus tool cost. Bars show magnitude. Try a final weight of 1 and zero cost: A and B tie despite two faulty calculations in B.');
        });
      }
    })
  };

  chapters[12]={
    intro:'A strong teacher can supply answers, reasoning examples or a probability distribution over the next token. Which prefixes the student sees matters as much as the targets.',
    lessons:[
      lesson('Knowledge distillation · soft targets','1503.02531',
        'A teacher assigns probabilities to many alternatives. The second-best token can carry useful information.',
        'Apply a temperature T to both sets of logits over a shared vocabulary. Minimize forward KL from teacher to student. Higher temperature reveals lower-probability alternatives. The conventional T² factor compensates for smaller gradients at high temperature. Ground-truth cross-entropy can be mixed in separately.',
        tex`L=T^2D_{KL}(p_T\Vert q_T),\quad p_T=\operatorname{softmax}(z_{teacher}/T)`,
        `# Teacher and student logits [N,V], valid positions only
p = F.softmax(teacher.detach()/T, dim=-1)
logq = F.log_softmax(student/T, dim=-1)
loss = T*T*F.kl_div(logq, p, reduction="batchmean")`,
        'Different token vocabularies require alignment or text-level distillation. Comparing unrelated token indices produces meaningless gradients.',
        'At high temperature the teacher distribution becomes…','Sharper|Flatter',1,'Scaling all logit differences down moves probabilities toward uniform.'),
      lesson('Rejection sampling & reasoning distillation',r1,
        'You can train on a teacher’s text even without access to its logits.',
        'Generate several worked answers per prompt, verify them and keep high-quality examples. Train a student on the resulting dataset with SFT. This offline route transfers demonstrated strategies. DeepSeek-R1 reports distilled Qwen and Llama students. With independent attempts of success probability p, at least one succeeds with the probability below.',
        tex`P(\text{one or more successes})=1-(1-p)^K`,
        `# Scores [B,K]; teacher tokens [B,K,T]
keep = (scores > threshold) & passes_checks
data = teacher_tokens[keep]
coverage = keep.any(dim=1).float().mean()`,
        'Easy prompts can dominate the accepted pool. Track coverage and cap examples per prompt.',
        'At p = 0.5 and K = 2, how often does at least one sample pass?', '0.75|1|0.25',0,'Both fail with probability 0.25.'),
      lesson('On-policy distillation · OPD','2306.13649',
        'At inference the student encounters prefixes caused by its own decisions.',
        'Sample replies from the current student. Ask a frozen teacher for feedback on those same prefixes. Fit the student’s next-token distribution there. Refresh the rollouts regularly as behavior changes. For a fixed loss, changing who generated the prefixes changes where gradients are spent.',
        tex`\mathbb E_{y\sim\pi_s}\sum_t D_{KL}\big(\pi_t(\cdot|x,y_{<t})\Vert\pi_s(\cdot|x,y_{<t})\big)`,
        `# Sample without gradients, then score the same sequence.
with torch.no_grad():
    ids = student.generate(prompt, do_sample=True)
    tgt = teacher(ids).logits[:, :-1].softmax(-1)
logq = student(ids).logits[:, :-1].log_softmax(-1)
per_token = F.kl_div(logq,tgt,reduction="none").sum(-1)
loss = per_token[response_mask].mean()`,
        'Teacher scoring costs grow with rollout length. A teacher may also struggle to recover from a badly corrupted prefix.',
        'Who samples the prefixes in on-policy distillation?', 'The frozen teacher|The current student',1,'The teacher evaluates states visited by the learner.')
    ],
    lab:lab('Teach the next token','Two models share a vocabulary of three illustrative tokens. Follow the probability mass as the student learns.',{
      'Soft targets'(el){
        let logits=[0,1,-1];
        const softmax=(v,t)=>{const a=v.map(z=>Math.exp(z/t));return a.map(z=>z/(3*avg(a)));};
        const draw=controls(el,[['t','Temperature',1,.5,5,.1],['lr','Step size',1,.1,2,.1]],({t,lr},out)=>{
          const p=softmax([2,.4,-1],t),q=softmax(logits,t);
          const kl=3*avg(p.map((v,i)=>v*Math.log(v/q[i])));
          out.innerHTML=['blue','gray','clear'].map((w,i)=>`<strong>${w}</strong>`+bars([['Teacher',p[i]],['Student',q[i],fmt(q[i]),coral]])).join('')+
            tiles([['KL',fmt(kl)],['T² × KL',fmt(t*t*kl)]])+button('Train one step','step')+
            note('Update each student logit by step size × T × (teacher probability − student probability). Try lowering temperature again after training.');
          out.querySelector('button').onclick=()=>{logits=logits.map((v,i)=>v+lr*t*(p[i]-q[i]));draw();out.querySelector('button').focus({preventScroll:true});};
        });
      }
    })
  };
})();
