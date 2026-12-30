// Each chapter has a worked miniature example, independent of the adjustable laboratory.
const traces=[
  [],
  [['Token IDs','“Snow is” becomes two IDs in our toy vocabulary. The model looks up two embedding vectors.'],['Hidden states','A causal block lets “is” read both tokens. “Snow” can only read itself.'],['Logits','Suppose the final position gives scores 2, 1, 0 to “white”, “cold”, “loud”.'],['Next token','Softmax assigns 66.5%, 24.5%, 9.0%. Greedy decoding appends “white”, then another pass predicts what follows.']],
  [['Collect','Imagine collecting 100 articles. Keep metadata so you can audit the origin of each page.'],['Filter','Drop 15 broken pages. The language and quality filters also need checks for false positives.'],['Deduplicate','Remove 10 repeated copies and 5 evaluation overlaps. This leaves 70 articles.'],['Tokenize','Turn the text into token IDs and insert document boundaries. Sample from these documents according to the data mixture.']],
  [['Residual stream','Track one position in a model of width 4096. Its state is a vector of 4096 numbers.'],['Attention','Normalize, project to queries, keys and values, then mix earlier information into the current position. Add the projected result back.'],['Router','In a sparse block, a learned router might pick experts 3 and 7 with weights 0.8 and 0.2.'],['Expert outputs','Combine the two vectors with those weights and add the result to the residual stream. The width remains 4096.']],
  [['Predict','The training text ends in “Snow is white”. After “is”, the model gives “white” probability 0.25.'],['Measure loss','This target costs −ln(0.25) ≈ 1.386 nats. Raising the probability to 0.5 would halve that loss.'],['Backpropagate','For softmax cross-entropy, the target logit gradient is p − 1 = −0.75. Other logits have positive gradients equal to their probabilities.'],['Update','Gradient descent locally pushes the target score up. Shared weights mean an update also affects many other predictions.']],
  [['Split batch','With four data-parallel workers, give each worker two sequences per microbatch.'],['Accumulate','Take eight microbatches before stepping. Each worker processes 16 sequences.'],['Synchronize','Average gradients across workers. With equal token counts and correct loss scaling, this gives the gradient over all 64 sequences.'],['Step','Run the optimizer once. At 2048 unpadded tokens per sequence, that update used 131,072 tokens.']],
  [['Base checkpoint','Start from a general language model. Record a held-out score for both general text and the target domain.'],['Remix data','Suppose the new stream contains 60% math and 40% general text. Retaining general data can reduce forgetting.'],['Continue training','Apply next-token loss on the new stream at a reduced learning rate. Monitor both sets throughout.'],['Validate','A gain on math may come with worse general performance. Compare checkpoints at the same token budget.']],
  [['Prompt','The user asks “2 + 2?”. A template marks where user content ends and the assistant starts.'],['Demonstration','The target completion is “4” followed by the end marker. Both are part of the gold sequence.'],['Mask','Prompt tokens supply context but receive no direct prediction loss in this example. The logits immediately before each answer token predict it.'],['Average loss','Token losses of 0.2 and 0.1 give (0.2 + 0.1) / 2 = 0.15. Dividing by the prompt length would dilute the signal.']],
  [['Prompt','Ask for a child-friendly explanation of gravity. Sample two candidate answers.'],['Rank','A reader chooses A over B for clarity. This gives a relative preference without assigning an absolute score.'],['Score gap','If the reward model scores A at 2 and B at 1, its Bradley–Terry probability for A is sigmoid(1) ≈ 0.731.'],['Two routes','Optimize a policy against a trained reward model, or use a direct preference loss such as DPO on the pairs themselves.']],
  [['Sample','A policy with two actions assigns P(A) = P(B) = 0.5. It samples A.'],['Reward','A verifier gives reward 1. A baseline of 0.4 leaves an advantage of +0.6.'],['Gradient','For A’s binary logit, the log-probability gradient is 1 − 0.5. Multiplying by the advantage gives +0.3.'],['New policy','A gradient ascent step of size 1 moves the logit from 0 to 0.3. P(A) becomes sigmoid(0.3) ≈ 0.574.']],
  [['Four answers','For 17 × 24, sample 408, 398, 408 and 418. A correct-answer verifier returns [1, 0, 1, 0].'],['Normalize','The group mean and population standard deviation are both 0.5. GRPO advantages are approximately [+1, −1, +1, −1].'],['Token ratios','A sampled token went from probability 0.2 to 0.26. Its current-to-old ratio is 1.3. This compares policies on the same prefix.'],['Clip','With advantage +1 and a 20% clip, the lower of 1.3 and 1.2 is 1.2. That reward term has stopped pushing the ratio up. Try a negative advantage in the PPO lab.']],
  [['Task','Ask an agent to fix a rounding bug in a toy calculator. Give it a test runner.'],['Act','The agent reads a failing test, edits the function and reruns the tests. Each tool result extends the context.'],['Verify','A separate evaluator checks hidden cases. A reward based only on visible tests could favor hard-coded answers.'],['Assign credit','A final score can reinforce every sampled action, including useless ones. Step feedback may help if the intermediate judgments are reliable.']],
  [['Teacher','At one prefix, a teacher gives token probabilities [0.8, 0.2].'],['Student','The student gives [0.5, 0.5]. Keeping both probabilities communicates how plausible the second token is.'],['Match','Forward KL is 0.8 ln(1.6) + 0.2 ln(0.4) ≈ 0.193 nats. The minimum occurs when both distributions match.'],['Next prefix','In on-policy distillation the student generates the next token, then the teacher evaluates the context the student actually reached.']],
  [['Hold out','Set aside a problem before training and check the corpus for duplicates.'],['Sample','Generate four independent solutions using the same decoding settings. Suppose one passes all tests.'],['Estimate','A uniformly selected pair of these four solutions contains the passing solution half the time. This gives a pass@2 estimate of 0.5.'],['Report','Report the sample count, decoding parameters and checker. A user without a checker may struggle to identify the passing answer.']]
]
function mountTrace(c){
  const el=document.querySelector('#trace')
  el.innerHTML=`<div class="eyebrow">WORKED EXAMPLE</div><div class="steps">${traces[c].map(([name],i)=>`<button aria-pressed="false"><span>${i+1}</span>${name}</button>`).join('')}</div><div class="traceText" aria-live="polite"></div>`
  const steps=el.querySelectorAll('button')
  steps.forEach((b,i)=>b.onclick=()=>{
    steps.forEach(other=>other.setAttribute('aria-pressed',other===b))
    el.querySelector('.traceText').textContent=traces[c][i][1]
  })
  steps[0].click()
}
const glossary={
  'token':'One unit in the tokenizer vocabulary. A token can represent a word, part of a word or even a byte.',
  'logit':'An unnormalized score. Softmax turns a vector of logits into probabilities.',
  'loss':'A scalar quantity the optimizer tries to reduce on training examples.',
  'gradient':'The vector of partial derivatives. It tells you how a small change in parameters changes the loss locally.',
  'batch':'A group of training examples used together to estimate an update.',
  'checkpoint':'A saved snapshot of model weights, sometimes with optimizer and data-loader state.',
  'policy':'The distribution over next actions. In a language model the actions are usually tokens.',
  'reward':'A scalar evaluation of a sampled action or trajectory.',
  'advantage':'An estimate of how much better a sampled action was than a baseline.',
  'rollout':'A sequence of sampled actions and observations generated by interacting with a task.',
  'baseline':'A comparison value subtracted from a return to reduce the variance of a gradient estimate.',
  'KL':'Kullback–Leibler divergence. An asymmetric measure of distribution mismatch, zero for identical distributions.',
  'reference':'A comparison policy, often a frozen checkpoint, used to measure changes in behavior.',
  'SFT':'Supervised fine-tuning. The model learns from examples of desired responses.',
  'RL':'Reinforcement learning. Feedback on sampled actions guides updates to a policy.',
  'verifier':'A checker that evaluates an answer or trajectory, for example by running unit tests.',
  'epoch':'One pass over the training set.',
  'context':'The tokens available to the model when it produces a prediction.'
}
function annotate(el){
  const terms=new RegExp('\\b('+Object.keys(glossary).join('|')+')(s?)\\b','gi')
  const seen=new Set()
  const walker=document.createTreeWalker(el,NodeFilter.SHOW_TEXT)
  const nodes=[]
  while(walker.nextNode())nodes.push(walker.currentNode)
  for(const node of nodes){
    const text=node.data
    let pos=0
    for(const m of text.matchAll(terms)){
      const term=Object.keys(glossary).find(t=>t.toLowerCase()===m[1].toLowerCase())
      if(seen.has(term))continue
      seen.add(term)
      const b=document.createElement('button')
      b.className='term';b.textContent=m[0];b.title=glossary[term]
      b.onclick=()=>{
        const box=document.querySelector('#definition')
        box.textContent=term+' — '+glossary[term]
        box.hidden=false
      }
      node.before(text.slice(pos,m.index),b);pos=m.index+m[0].length
    }
    node.data=text.slice(pos)
  }
}
