// Evidence is scoped to the named release and linked source. An unknown is not a negative result.
(() => {
  const paper = id => 'https://arxiv.org/pdf/' + id;
  const card = id => 'https://huggingface.co/' + id;
  const glm = version => 'https://z.ai/blog/glm-' + version;
  const v3 = paper('2412.19437');
  const r1 = paper('2501.12948');
  const models = [];
  function model(family, name, summary, url, rows) {
    models.push({family, name, summary, stages: rows.map(([name, detail, status='Confirmed', source=url]) =>
      ({name, detail, status, source}))});
  }
  const unknown = (name, detail) => [name, detail, 'Undisclosed'];
  const partial = (name, detail) => [name, detail, 'Partial'];

  model('DeepSeek', 'DeepSeek-V4.1-Flash', 'Images enter from the start. In post-training, the focus shifts to synthesizing tasks and environments for agents.',
    card('deepseek-ai/DeepSeek-V4.1-Flash'), [
      ['Architecture', 'A 20-layer causal encoder feeds a 20-layer decoder. Projecting the global key/value cache from the encoder lets the model spend less work reading a long prompt than it does generating each new token.'],
      ['Pre-training', '45 trillion tokens from scratch. A vision encoder and projector supply image embeddings alongside text. Training uses 64K sparse attention and extends context to 1M tokens at the 34T mark.'],
      ['SFT', 'Supervised fine-tuning starts the published post-training sequence. This gives the policy demonstrations before learning from its own attempts.'],
      partial('RL', 'The team scaled synthetic agent tasks, environments and rollouts. The release identifies RL but does not name its precise objective. Compare with the more detailed V4 recipe.'),
      ['Distillation', 'On-policy distillation (OPD) follows RL. The student generates the contexts in which it receives teacher guidance.']
    ]);

  model('GLM', 'GLM-5.3', 'A controlled comparison with GLM-5.2. The base stays fixed while the team scales the variety of tasks, environments and post-training compute.',
    glm('5.3'), [
      ['Architecture', 'The training stack retains IndexShare for efficient attention over long contexts. The slime framework lets rollouts and training proceed asynchronously.'],
      ['Pre-training', 'Z.ai reused the GLM-5.2 base checkpoint. Z.ai attributes the gains to post-training.', 'Confirmed', card('zai-org/GLM-5.3')],
      unknown('SFT', 'The release does not isolate a new supervised data mixture or SFT schedule for this update.'),
      ['RL', 'Single-rollout Asynchronous Optimization (SAO) with compaction carries over from GLM-5.2. Long tasks can continue after earlier context is condensed. The learner can use individual attempts without waiting for a full group.'],
      ['Rewards', 'For some tasks, generated verifiers check the final environment state. The team tests them against reference solutions, doing nothing and unsolved states before trusting the binary reward.'],
      unknown('Distillation', 'The release does not detail a separate student or teacher schedule for 5.3.')
    ]);

  model('GLM', 'GLM-5.4', 'A loop adds computation inside a forward pass. Compare this with spending extra inference time generating more reasoning tokens.',
    glm('5.4'), [
      ['Architecture', 'The Loop Transformer runs 28 shared layers twice. The second pass refines the first pass’s hidden states using the same weights. Sparse attention and KV caching support long inputs.', 'Confirmed', 'https://docs.z.ai/guides/llm/glm-5.4'],
      ['Pre-training', 'The team converted an existing pretrained base through continued training. Per-token gates control the residual update at each iteration so activations stay in a range downstream layers can handle.'],
      unknown('SFT', 'The architecture report does not specify the supervised examples or loss masking for this version.'),
      unknown('RL', 'The report does not identify a policy optimizer. The earlier GLM-5.3 recipe is insufficient evidence for this version.'),
      unknown('Distillation', 'No release-specific teacher or distillation procedure is identified in the linked overview.')
    ]);

  model('DeepSeek', 'DeepSeek-V4', 'Pro and Flash first develop separate specialists. One student then learns to combine their skills.',
    card('deepseek-ai/DeepSeek-V4-Pro'), [
      ['Architecture', 'The mixture-of-experts models combine Compressed Sparse Attention (CSA) with Heavily Compressed Attention (HCA) to reduce long-context costs.'],
      ['Pre-training', 'Both models train on over 32 trillion tokens. The team uses the Muon optimizer for training stability and convergence.'],
      ['SFT', 'Separate domain specialists receive supervised examples. These specialists are entire teacher models, distinct from the routed expert layers inside a mixture-of-experts network.'],
      ['RL', 'GRPO further trains the specialists. Multiple responses to a prompt supply the comparison group for the update.'],
      ['Distillation', 'On-policy distillation consolidates the separate specialists into a unified model using contexts sampled by the student.']
    ]);

  model('DeepSeek', 'DeepSeek-V3.2', 'Sparse attention arrives through continued pre-training. Specialist demonstrations and mixed-task GRPO follow.',
    paper('2512.02556'), [
      ['Architecture', 'DeepSeek Sparse Attention (DSA) uses an indexer to select a subset of earlier tokens for full attention.'],
      ['Pre-training', 'The team starts from a 128K V3.1-Terminus base checkpoint and adapts it in two stages, warming up the indexer before sparse training.'],
      ['SFT & distillation', 'Task-specific models supply demonstrations for the unified student. This transfers several capabilities before the student samples its own responses.'],
      ['RL', 'One GRPO phase mixes reasoning, agent tasks and human alignment. The report studies off-policy masking to limit updates from stale samples.']
    ]);

  model('DeepSeek', 'DeepSeek-R1-Zero', 'What if a pretrained model goes straight to RL? This experiment removes the preliminary supervised reasoning step.',
    r1, [
      ['Architecture', 'The V3 backbone combines a sparse mixture of experts with multi-head latent attention (MLA).', 'Confirmed', v3],
      ['Pre-training', 'The experiment starts from DeepSeek-V3-Base. The policy already has language skills when reinforcement learning starts.'],
      ['SFT', 'Skipped before RL. The model has no initial set of reasoning demonstrations to imitate in this stage.'],
      ['RL', 'GRPO compares sampled solutions. Rules score answer correctness and required formatting, leaving the model free to discover its own reasoning strategies.'],
      ['Limitations', 'Some responses mix languages or read poorly. These outcomes motivated the cold-start examples in R1.']
    ]);

  model('DeepSeek', 'DeepSeek-R1', 'A cycle of demonstrations, practice, selection and further practice illustrates why a training pipeline can revisit SFT.',
    r1, [
      ['Pre-training', 'The starting point is DeepSeek-V3-Base, the same pretrained backbone used in R1-Zero.'],
      ['SFT', 'Cold-start examples demonstrate readable reasoning before the first policy update.'],
      ['Reasoning RL', 'GRPO rewards successful reasoning. A language-consistency signal also encourages answers in the intended language.'],
      ['Second SFT', 'Rejection sampling selects reasoning traces. The team combines them with general examples and fine-tunes the base on roughly 800,000 examples.'],
      ['Final RL', 'A broader RL stage includes helpfulness and harmlessness alongside reasoning.'],
      ['Distillation', 'The separate R1-Distill releases fine-tune smaller Qwen and Llama models on curated examples. A student can learn from a strong policy without replaying its RL run.']
    ]);

  model('DeepSeek', 'DeepSeek-V3', 'A general-purpose mixture of experts with an extra prediction objective during pre-training.',
    v3, [
      ['Architecture', 'Multi-head latent attention compresses the KV cache. DeepSeekMoE routes tokens to a subset of experts.'],
      ['Pre-training', '14.8 trillion tokens, FP8 mixed precision and multi-token prediction. Extra prediction heads add supervision about future tokens.'],
      ['SFT', 'Specialists provide candidate reasoning examples, filtered by rejection sampling. The base model is fine-tuned for two epochs.'],
      ['RL', 'GRPO uses rule-based checks where answers can be verified and learned rewards for tasks requiring judgment.']
    ]);

  model('GLM', 'GLM-5.2', 'Long tasks finish at very different times. Training one rollout at a time avoids waiting for the slowest answer in a group.',
    glm('5.2'), [
      ['Architecture', 'IndexShare reuses an indexer across four sparse attention layers. Multi-token prediction assists speculative decoding.', 'Confirmed', card('zai-org/GLM-5.2')],
      unknown('Pre-training', 'The linked release does not give a complete token mixture for this base.'),
      unknown('SFT', 'The release does not break down the supervised stage for each expert.'),
      ['RL', 'Single-rollout Asynchronous Optimization (SAO) uses individual rollouts for agent training. This changes how the learner estimates an advantage when trajectories vary greatly in length.', 'Confirmed', paper('2607.07508')],
      ['Distillation', 'The slime framework runs on-policy distillation in parallel to transfer capabilities from more than ten teachers to the final model.']
    ]);

  model('GLM', 'GLM-5', 'Sequential RL improves different skills in turn. Cross-stage distillation helps bring those skills back together.',
    paper('2602.15763'), [
      ['Architecture', 'The model uses DeepSeek Sparse Attention (DSA) to select relevant tokens and reduce attention work.'],
      ['Pre-training', 'The base training budget totals 28.5 trillion tokens. Long-context training includes agent interactions.'],
      ['SFT', 'Multi-task demonstrations introduce skills at context lengths up to 202,752 tokens. The report also describes quantization-aware training during SFT.'],
      ['RL', 'A GRPO-based objective uses IcePop filtering to manage differences between the rollout and training policies. Asynchronous workers separate generation from learning.'],
      ['Distillation', 'On-policy cross-stage distillation lets one student learn from checkpoints with complementary strengths.']
    ]);

  model('GLM', 'GLM-4.5', 'Supervised learning plays two roles, first teaching each specialist and later combining their abilities.',
    paper('2508.06471'), [
      ['Architecture', 'A mixture of experts supports both reasoning and direct response modes.'],
      ['Pre-training', 'The report describes a multi-stage 23-trillion-token training curriculum.'],
      ['SFT', 'Small cold-start datasets initialize experts. A subsequent unified SFT pass distills expert demonstrations into one model.'],
      ['RL', 'The reported GRPO variant omits the KL loss term. This illustrates why two implementations of the same algorithm may behave differently.']
    ]);

  model('Qwen', 'Qwen3', 'One family illustrates two paths. Larger models learn through staged RL, while smaller models learn from teachers.',
    paper('2505.09388'), [
      ['Architecture', 'The family includes dense and mixture-of-experts variants. Both can switch between thinking and direct answers.'],
      ['Pre-training', 'Around 36 trillion tokens span 119 languages and dialects. Broad training gives way to higher-quality reasoning data and then long-context training.'],
      ['SFT', 'The flagship pipeline starts with long reasoning examples. After reasoning RL, another supervised pass fuses thinking and direct-response modes.'],
      ['RL', 'GRPO trains the reasoning policy on prompts with verifiers. A later general RL stage expands the range of tasks.'],
      ['Distillation', 'Smaller models first imitate teacher outputs offline. In on-policy distillation they generate their own continuations and receive teacher feedback on those contexts.']
    ]);

  model('Qwen', 'Qwen3.5-397B-A17B', 'A multimodal mixture of experts illustrates how architecture, training data and agent infrastructure change together.',
    card('Qwen/Qwen3.5-397B-A17B'), [
      ['Architecture', 'Each block group combines three Gated DeltaNet layers and one gated attention layer with routed experts.'],
      ['Pre-training', 'Early fusion places visual and language tokens in joint training, giving the model opportunities to learn relationships across modalities.'],
      unknown('SFT', 'The model card does not provide a supervised loss or dataset breakdown.'),
      partial('RL', 'The release reports asynchronous RL across agent environments with progressively more complex tasks. It does not specify the policy objective.')
    ]);

  model('Qwen', 'Qwen3.6-35B-A3B', 'A model card can tell you exactly how to build a network while leaving much of the training recipe open.',
    card('Qwen/Qwen3.6-35B-A3B'), [
      ['Architecture', 'Ten groups each alternate three Gated DeltaNet layers with one gated attention layer. All use MoE feed-forward computation.'],
      partial('Pre-training', 'The card lists pre-training and post-training without breaking down the token budget or curriculum.'),
      unknown('SFT', 'The card does not identify a supervised fine-tuning schedule.'),
      unknown('RL', 'The architecture and benchmark results do not identify the RL objective.')
    ]);

  model('Qwen', 'Qwen3.8-Max', 'The release tracks task performance as RL scales, with limited detail on the underlying optimizer.',
    'https://qwen.ai/blog?id=qwen3.8', [
      unknown('Pre-training', 'The linked report does not describe the complete pre-training curriculum.'),
      unknown('SFT', 'No separate SFT data recipe is provided in the report.'),
      partial('RL', 'The team reports gains on real-work benchmarks over the course of RL training. This documents the stage but leaves the algorithm and reward construction open.')
    ]);

  model('Qwen', 'Qwen-AgentWorld', 'What if the language model predicts the environment’s response to an action? This simulator offers a concrete example of sequence-level optimization.',
    'https://qwen.ai/blog?id=qwen-agentworld', [
      ['Pre-training', 'Continued pre-training uses interaction histories. Turns with little new information can remain visible as context while being masked out of the training loss.'],
      ['SFT', 'Rejection sampling selects 7,094 examples that demonstrate how to reason about the next environment state.'],
      ['RL', 'Group Sequence Policy Optimization (GSPO) uses hybrid feedback. A model judge applies a rubric while rules check outputs that have exact answers.']
    ]);

  model('Llama', 'Llama 3 405B', 'A preference model can help choose training data before the policy learns directly from preference pairs.',
    paper('2407.21783'), [
      ['Architecture', 'A dense Transformer uses grouped-query attention to share keys and values across multiple query heads.'],
      ['Pre-training', 'The flagship model trains on 15.6 trillion text tokens. The team extends the context window after the main pre-training phase.'],
      ['SFT', 'Rejection sampling uses a reward model to select high-quality answers for supervised learning. The team repeats the process over several rounds.'],
      ['Preference learning', 'Direct Preference Optimization (DPO) follows SFT in each round. It trains on preferred and rejected answers. The team selected this method after comparing several optimizers.']
    ]);

  model('Llama', 'Llama 4 Maverick', 'Online policy learning and offline preference learning can occur in the same pipeline.',
    'https://ai.meta.com/blog/llama-4-multimodal-intelligence/', [
      ['Architecture', 'A multimodal mixture of experts routes tokens through subsets of the network.'],
      ['Pre-training', 'The Llama 4 mixture contains more than 30 trillion tokens across text, images and video. A shared training stream supports cross-modal learning.'],
      ['SFT', 'Lightweight supervised fine-tuning establishes the behavior needed to start sampling responses.'],
      partial('RL', 'Online RL comes next. The release gives the stage order but does not name a particular policy-gradient algorithm.'),
      ['Preference learning', 'A lightweight DPO pass follows online RL. The two objectives play complementary roles.'],
      ['Distillation', 'Meta also credits distillation from the larger Behemoth teacher. The summary does not position it as a final step.']
    ]);

  model('OpenAI', 'InstructGPT', 'The classic RLHF example separates demonstrations, comparisons and optimizing a policy against the learned reward.',
    paper('2203.02155'), [
      ['Pre-training', 'The project starts from GPT-3 checkpoints. Fine-tuning reuses the language skills already present in those weights.'],
      ['SFT', 'Human labelers demonstrate desired answers to prompts. The model learns to imitate those answers.'],
      ['Rewards', 'Labelers rank several model responses. A learned reward model turns comparisons into a scoring function.'],
      ['RL', 'PPO optimizes the learned reward with a KL penalty against the supervised policy. The PPO-ptx variant also mixes in pre-training gradients to reduce regressions.']
    ]);

  model('OpenAI', 'OpenAI o1', 'Training longer and letting an already trained model think longer are two different ways of spending compute.',
    'https://openai.com/index/learning-to-reason-with-llms/', [
      unknown('Architecture', 'The reasoning overview does not publish an architectural specification.'),
      unknown('Pre-training', 'The release does not provide a token budget or complete pre-training mixture.'),
      unknown('SFT', 'The release does not provide a supervised reasoning curriculum.'),
      partial('RL', 'OpenAI reports large-scale RL to improve reasoning. The exact objective remains unspecified.')
    ]);

  model('Anthropic', 'Claude', 'Anthropic describes a family-level process. Individual releases can differ.',
    'https://alignment.anthropic.com/training/interventions/', [
      partial('Pre-training', 'Anthropic describes training on a broad corpus. The overview does not give a per-model data mixture.'),
      ['SFT', 'The model learns from transcripts produced by earlier Claude models and documents designed to teach desired behavior, including material based on Claude’s constitution.'],
      partial('RL', 'A longer capability phase precedes a shorter phase emphasizing behavior, alignment and communication. The overview does not specify one policy optimizer for every release.')
    ]);

  model('Google', 'Gemini 1.0', 'The original Gemini report explains how multimodal pre-training and human preference feedback fit together.',
    'https://deepmind.google/gemini/gemini_1_report.pdf', [
      ['Architecture', 'A Transformer-based model accepts several modalities in the same context.'],
      ['Pre-training', 'The multilingual training mixture combines text and code with images, audio and video.'],
      ['SFT', 'Demonstrations show a desired answer given a prompt. Some model-generated examples receive human review or revision.'],
      ['Rewards', 'Feedback from human raters trains reward models. Comparing two answers can be easier than writing a complete ideal answer.'],
      partial('RL', 'The report describes iterative reinforcement learning from feedback. It does not provide the full optimizer configuration.')
    ]);

  model('Google', 'Gemini Deep Think for ICPC', 'A specialized research model for programming competitions. Its recipe is scoped to the competition system.',
    'https://deepmind.google/blog/gemini-achieves-gold-medal-level-at-the-international-collegiate-programming-contest-world-finals/', [
      partial('Pre-training', 'The team credits advances in pre-training but does not specify a dataset or token count.'),
      unknown('SFT', 'The competition report does not identify a supervised demonstration schedule.'),
      partial('RL', 'The model practices reasoning and writing code on difficult programming problems, learning from outcome feedback. The precise update rule is unspecified.'),
      ['Inference', 'Parallel thinking explores multiple candidate approaches at inference time. This spends additional compute on a particular problem without a parameter update.']
    ]);

  window.models = models;
})();
