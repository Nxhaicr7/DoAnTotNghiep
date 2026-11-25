# IDM-VTON and Diffusion Models: A Self-Paced Learning Guide

## How to use this document

This file covers everything you asked for, in the same progressive order: basics, computer
vision prerequisites, generative AI fundamentals, Stable Diffusion and SDXL, IDM-VTON's own
architecture, training and fine-tuning, the VITON-HD dataset, evaluation, experimental
methodology, real-world inference, how to measure your own hardware, and the research mindset
for framing this as a thesis rather than a software project.

No implementation code appears anywhere in this file. That is deliberate. The goal is that by
the end, you can look at IDM-VTON's architecture and explain why every major piece exists, what
information flows through it, and what would break if you removed it, in your own words, to a
lecturer who is allowed to ask "why."

Every lesson ends with a short comprehension check. Write your own answers down, even briefly,
as you go, in your own notes or directly under each question in a copy of this file. Bring those
answers back to our next conversation. Don't skip a lesson's checks and move on; each later
lesson assumes the previous one is solid, exactly the way IDM-VTON's own architecture is built
in layers.

---

## Lesson 1: What is Virtual Try-On, and why is it hard?

*(You already saw this lesson in our conversation. It's repeated here so this file is complete
on its own.)*

**Virtual Try-On (VTON)** is a task: given a photo of a person and a photo of a garment,
produce a new photo of that person wearing that garment, with everything else, face, hair, body
shape, pose, background, other clothing, unchanged.

**Inputs:** a person image, a garment image (usually a clean flat or hanger product photo).
**Output:** one new image of the person wearing the garment.

**Why it's commercially useful:** online shoppers can't feel fabric or see fit before buying.
Uncertainty drives abandoned carts and returns. A convincing preview reduces that uncertainty.

**Why it's hard.** Four named problems, each worth remembering by name:

- **Deformation**: a flat garment photo has no folds, no stretch, no sense of a body under it.
  It must be reshaped to match a specific pose and body, with realistic wrinkles where fabric
  bunches.
- **Occlusion**: parts of the target region might already be covered by an arm, hair, or other
  clothing. The system must decide what stays hidden and what becomes visible.
- **Lighting consistency**: the garment photo was lit differently than the person's photo. Its
  shading must be repainted to match, or it looks pasted on.
- **Identity and detail preservation**: face, skin, and body must not shift at all, while
  logos, prints, and text on the garment must stay legible. Fine text/pattern preservation is a
  well-known weak point of generative models.

**Why you can't just paste the image on:** a flat product photo carries no information about
drape, no information about what's occluded, no information about the target lighting. A literal
paste looks flat, misaligned, wrongly lit, with a visible seam where real fabric has none.
Something has to *understand* the body and *regenerate* the garment onto it, not copy pixels.

**What IDM-VTON specifically targets:** doing this well on ordinary, uncontrolled ("in the
wild") photos, while keeping garment detail like logos and patterns sharp, which earlier
diffusion-based try-on methods struggled with.

```
person photo (pose, body, background)
        +
garment photo (flat, no pose information)
        |
        v
   [ system : still a black box for now ]
        |
        v
new photo: same person, same pose, same background,
now wearing the garment, correctly fit and lit
```

**Comprehension check, Lesson 1**

1. What are the two inputs and one output of a Virtual Try-On system, in your own words?
2. Name two of the four challenges and explain why each makes naive pasting fail.
3. If a friend asked "why can't this just Photoshop the shirt on," what would you say?
4. What kind of photos does IDM-VTON specifically try to handle well, and why does that matter
   for real shoppers rather than a controlled lab setting?

---

## Lesson 2: The computer vision building blocks IDM-VTON depends on

Before touching diffusion models, you need four vision concepts, because IDM-VTON's inputs are
built from them.

**Human pose estimation** predicts the 2D (or 3D) location of body joints, shoulders, elbows,
wrists, hips, knees, ankles, from an image, giving a skeleton. A classic tool for this is
OpenPose. This tells a system roughly how the body is arranged in the photo.

**DensePose** goes further than a skeleton of sparse points. It maps *every visible pixel* of a
person to a corresponding point on a standardized 3D human body surface model. Instead of just
knowing "here is an elbow," the system gets a dense, continuous correspondence between the 2D
photo and a 3D body surface, meaning it knows the orientation and curvature of the body surface
at every point, not just a handful of joints. This richer signal is what lets a garment later be
warped to match a body's actual 3D-ish shape and angle, not just its rough pose.

**Human parsing** (a form of semantic segmentation) assigns every pixel in the photo to a
category: background, hair, face, upper-body clothing, arms, lower-body clothing, shoes, and so
on. IDM-VTON's pipeline uses a specific parsing model called SCHP for this. This is how the
system knows exactly which pixels are "the current shirt" versus "skin" versus "background,"
which matters because you want to replace only the first category.

**Agnostic mask / agnostic representation.** Combine parsing and pose information, and you can
build a version of the person photo where the target clothing region has been erased, leaving a
"clothing-agnostic" view of the person: their body shape and pose are still visible, but what
they were originally wearing in that region is gone. The **agnostic mask** is simply the map of
exactly which pixels were erased. This agnostic image plus its mask is what actually gets handed
to the generative model as the canvas to fill in, conceptually similar to image inpainting,
except the mask here comes from precise body understanding rather than an arbitrary hand-drawn
region.

**Why IDM-VTON needs all four.** The generative model has to know, simultaneously: which exact
pixels it's allowed to change (the mask), what 3D-ish body shape and orientation underlies that
region (DensePose), and what surrounding context, skin, hair, other clothing, background, must
stay untouched (parsing). Miss any one of these and the model either erases things it shouldn't,
or has no idea how to shape the garment to the body underneath.

**Comprehension check, Lesson 2**

5. What's the practical difference between pose estimation and DensePose? Why does IDM-VTON
   need the denser one?
6. What does human parsing give you that pose estimation alone doesn't?
7. In one sentence: what is an agnostic mask, and what is it used for?
8. If the parsing model made a mistake and mislabeled part of the person's hair as "upper-body
   clothing," what would you expect to go wrong in the final output? Reason it through from what
   the mask is used for.

---

## Lesson 3: Diffusion models, the generative engine underneath

**Diffusion models** are a way to teach a neural network to generate realistic images by
learning to reverse a process of destroying images with noise.

**Forward diffusion process** (fixed, not learned): take a real image and add a small amount of
random (Gaussian) noise to it. Repeat this many times, over many "timesteps." Each step adds a
little more noise and keeps a little less of the original signal. After enough steps, the image
is pure random static, indistinguishable from noise. This process is simple math, not something
a network learns; you can even jump directly from the original clean image to "how noisy would
it be at step 500" in one calculation, which is exactly why it's cheap to generate training
examples at any noise level.

**Reverse diffusion process** (this is what gets learned): starting from pure noise, remove a
small amount of noise at each step, gradually revealing a plausible image. Since reversing the
whole process in one leap isn't tractable, it's done step by step, with a trained network
predicting, at each step, what to remove.

**Noise prediction.** The network, almost always a **UNet** (shape explained in Lesson 4), is
trained to look at a noisy image at some timestep, and the timestep number itself, and predict
the specific noise pattern that was added to produce it. Training compares that prediction
against the actual noise (which we know, because we generated it ourselves when creating the
noisy training example) using a simple squared-error loss:

```
loss = average over many examples of:  || actual_noise  -  predicted_noise ||^2
```

Once trained, generation works by starting from genuine random noise, no real image involved at
all, and repeatedly asking the network "what noise do you think is in this," subtracting a
portion of its answer, and repeating until a clean, realistic image emerges. Because it learned
the statistics of noise removal from real images, the end result looks like something from the
training distribution.

This is different from older generative approaches like GANs, which generate an image in one
shot from a generator network trained adversarially against a discriminator. Diffusion's many
small, iterative refinement steps tend to train more stably and produce more diverse, higher
fidelity results, at the cost of needing multiple network passes to generate one image, which is
why sampling can be slow and why a lot of engineering effort in this field goes into reducing the
number of steps needed.

**Latent space and the VAE.** Running this whole noisy-to-clean iteration directly on
full-resolution pixels, say a 1024x1024 image with 3 color channels, is expensive: every one of
the many timesteps means another full pass of a large network over a huge tensor. Stable
Diffusion's efficiency trick: compress the image first.

A **VAE (Variational Autoencoder)** is a network with two halves. An **encoder** compresses an
image into a much smaller numeric representation, the **latent**, that still captures the
image's essential content. A **decoder** reconstructs an image from that latent. The two are
trained together so that encoding then decoding gets you back something very close to the
original image. A typical setup might compress a 512x512x3 image down to a 64x64x4 latent, a
roughly 48-times reduction in the number of values.

Stable Diffusion runs its entire noisy-to-clean diffusion process inside that small latent space,
only using the VAE's decoder once, at the very end, to turn the final clean latent back into a
real pixel image.

**Why latent space instead of pixels:** it's dramatically cheaper to run many iterative steps
over a small tensor than a huge one; a well-trained VAE tends to discard perceptually
unimportant, high-frequency pixel noise while keeping meaningful structure, letting the diffusion
network spend its capacity on content that matters rather than pixel-level noise; and the
smaller working size makes higher final resolutions practical at all.

**Comprehension check, Lesson 3**

9. In your own words, what does the forward process do, and is it learned or fixed?
10. What exactly does the trained network predict at each reverse step?
11. Write the loss function idea in your own words, without looking back at the formula.
12. Why does Stable Diffusion compress images into a latent space before running diffusion,
    rather than working on raw pixels? Name at least two reasons.
13. What are the two halves of a VAE, and what does each one do?

---

## Lesson 4: Stable Diffusion and SDXL, how conditioning actually works

Stable Diffusion (and its larger successor, **SDXL**) combines three pieces you now have the
vocabulary for:

- The **VAE**, from Lesson 3: compresses images to latents and decompresses them back.
- The **UNet**: the actual trainable noise-predicting network, operating entirely in latent
  space.
- A **text encoder** (SDXL actually uses two): turns a text prompt into a numeric representation
  the UNet can use to steer what it generates.

**The UNet's shape.** "UNet" describes its structure: an encoder path that progressively shrinks
the input spatially while increasing how many feature channels it tracks (these shrinking stages
are called **down-blocks**), a bottleneck at the smallest size, and then a decoder path that
progressively grows back to the original size (the **up-blocks**), with direct connections
between matching down-block and up-block stages so fine spatial detail can skip past the
bottleneck. At every stage, it takes in the current noisy latent and the timestep, and outputs a
noise prediction. This network is the trainable heart of the whole system, and in SDXL's case it
is large, on the order of a few billion parameters. Remember the terms "down-block" and
"up-block"; they matter directly when we get to fine-tuning.

**Conditioning**, in general, means any information beyond the noisy latent and timestep that
steers what gets generated: a text prompt, a class label, another image, pose information. Text-
to-image is the most common case, but it's not the only one, and IDM-VTON's garment image is
itself a form of conditioning, covered in the next lesson.

**Cross-attention** is the usual mechanism for injecting conditioning into the UNet.

Back up one level to plain **attention**: given a set of "query" vectors, a set of "key"
vectors, and a matching set of "value" vectors, attention computes, for each query, a weighted
sum of the values, where the weight given to each value is based on how similar its
corresponding key is to that query. This lets a model dynamically decide, per position, what
other information is relevant to pull in.

**Self-attention**: queries, keys, and values all come from the same sequence, for instance,
different spatial locations within the image's own feature map attending to each other. This lets
distant regions of an image directly influence one another, something plain convolution, which
only looks at a small local neighborhood, can't easily do.

**Cross-attention**: queries come from one sequence (the image's internal features at some UNet
layer) while keys and values come from a *different* sequence (the conditioning information,
such as text embeddings). This lets each spatial location in the UNet's feature map look up and
pull in whatever conditioning information is relevant to it, for example, letting the region of
the latent corresponding to "torso" specifically attend to whatever conditioning describes what
should appear there.

**How an input image, not just text, can influence generation:** an image can be turned into a
numeric embedding, using an image encoder such as a CLIP-style model, and then treated exactly
like a text embedding, cross-attended into the UNet the same way. Alternatively, image
information can be merged in more directly through an additional network branch that processes
the image and fuses its features into the main network. Both are legitimate strategies, and, as
you'll see next lesson, IDM-VTON actually uses both simultaneously, for different purposes.

**Comprehension check, Lesson 4**

14. Name the three main pieces of Stable Diffusion and, in one line each, what each one does.
15. What's the difference between a down-block and an up-block? Which one do you think matters
    most for preserving fine spatial detail, and why?
16. Explain, without the word "attention" itself, what self-attention lets a network do that
    plain convolution can't.
17. What's the actual difference between self-attention and cross-attention? Be specific about
    where the keys and values come from in each.
18. Name two different ways an image, rather than text, could be used to condition a diffusion
    model's generation.

---

## Lesson 5: Inside IDM-VTON, the complete architecture

**What IDM-VTON is:** a diffusion-based virtual try-on model, built on a pretrained SDXL
inpainting-style backbone, specifically designed to preserve fine garment detail, logos, text,
patterns, better than earlier diffusion-based try-on methods, while working on realistic,
uncontrolled photos.

**The major components:**

**TryonNet.** The main denoising UNet, derived from SDXL. This is what actually performs the
iterative noise removal in latent space, eventually producing the final generated latent. Its
inputs at every step include: the current noisy latent, the timestep, the agnostic person
representation and mask (from Lesson 2), pose/DensePose information, and conditioning signals
about the garment, described next.

**GarmentNet.** A second UNet-like network, structurally similar to TryonNet, whose only job is
to look at the garment image alone and extract detailed visual features from it at several
internal resolutions, capturing fine texture, exact color, pattern, logo detail. These features
are then fused into TryonNet at matching layers, through a self-attention-style mechanism, so
information can flow between the two networks. This is the path responsible for preserving fine
garment detail, because it passes in features that are still close to the garment's raw visual
information, rather than only a heavily compressed summary.

**IP-Adapter (Image Prompt Adapter).** Takes a single, high-level, compressed embedding of the
whole garment image, typically from a CLIP-style image encoder, and injects it into TryonNet via
cross-attention, the same mechanism used for text conditioning. This gives the model a
"big-picture" sense of what the garment broadly is, its style, category, overall color, even
before any fine-grained detail is considered.

So the paper's own framing is a **dual-module conditioning strategy**: IP-Adapter carries
coarse, high-level semantics; GarmentNet carries fine, low-level detail. Two separate pathways,
two separate jobs.

**Text conditioning.** IDM-VTON also feeds in a text description of the garment, provided or
auto-generated, through the ordinary SDXL cross-attention pathway, exactly like a normal text
prompt. This gives a third signal, one that can express things like material or style in ways an
image embedding alone might not cleanly separate out.

**How the person's body enters:** through the agnostic representation and mask, plus the
pose/DensePose information, all encoded and aligned spatially with the latent, then fed into
TryonNet as extra conditioning input, so at every denoising step, the network knows exactly what
to preserve, what shape to respect, and what region needs filling.

**Why identity is preserved:** because everything outside the target clothing region, face,
hair, other clothing, background, is handed to the model directly as unmasked, given information,
not something it has to invent. The task is closer to filling in a specific, well-defined masked
region (inpainting) than generating a whole new image from nothing, and that's precisely why the
rest of the person stays recognizable.

**Why garment appearance is preserved:** because of the deliberate two-path conditioning above,
GarmentNet for fine detail, IP-Adapter for coarse semantics, plus the text description as a
third, complementary signal.

**The full data flow, step by step:**

```
1. Preprocess the person photo: run pose/DensePose and human parsing.
   -> produces the agnostic representation + agnostic mask (Lesson 2).

2. Encode into latent space: the VAE compresses the agnostic representation
   (and, during training, the ground-truth photo) into latents.
   Pose/mask information is resized to align spatially with the latent grid.

3. Prepare garment conditioning: the garment image goes through GarmentNet
   (multi-resolution features) and through a CLIP-style encoder for the
   IP-Adapter (one global embedding). A text caption of the garment is
   also prepared.

4. Start from noise (inference) or a noised real latent (training) at some
   timestep t.

5. TryonNet takes: the noisy latent, t, the agnostic + pose conditioning,
   and cross-attends to the garment conditioning from steps 3.
   -> predicts the noise present.

6. Subtract a portion of the predicted noise, moving from step t to t-1.
   Repeat steps 5-6 across many timesteps.

7. The VAE decoder turns the final clean latent into a real pixel image:
   the generated try-on result.
```

**Comprehension check, Lesson 5**

19. What does GarmentNet do, and why does it need to be a separate network rather than just
    another input into TryonNet directly?
20. What does the IP-Adapter contribute that GarmentNet alone doesn't?
21. Explain, in your own words, why using an agnostic representation, rather than generating the
    whole image from scratch, is what keeps the person's face and background unchanged.
22. Walk through the seven-step data flow above from memory, without looking, and check
    afterward what you missed.
23. Suppose GarmentNet were removed entirely and only the IP-Adapter's single global embedding
    were used for garment conditioning. What specific kind of quality problem would you predict,
    and why, based on what each module is responsible for?

---

## Lesson 6: Training and fine-tuning, what actually changes

**What training optimizes.** During training, you have paired ground-truth data: a real photo
of a specific person actually wearing a specific garment, matching the garment image you also
have. The task is the same noise-prediction objective from Lesson 3, now conditioned on the
agnostic person representation and the garment information, and supervised against the real
noise added to the *real* ground-truth photo's latent:

```
loss = average over (random timestep t, random noise) of:
       || actual_noise  -  TryonNet(noisy_latent, t, agnostic+pose, garment_conditioning) ||^2
```

In plain language: "given this exact person's shape and pose, and this exact garment, learn what
correctly removing noise, step by step, toward the real photographed outcome looks like."

**What's normally frozen.** The VAE and the CLIP-style encoders used to build conditioning
embeddings are typically kept frozen: they're general-purpose, already well trained for a broad
task, and not specific to try-on. The parts that actually need to learn try-on behavior are
TryonNet, GarmentNet, and the IP-Adapter's own small projection layers.

**Full fine-tuning** means updating every weight in those trainable-by-design modules with
ordinary gradient descent, exactly like training from scratch except starting from pretrained
weights. This requires storing gradients and optimizer state (for example, Adam's running
averages) for every one of potentially billions of parameters, which is exactly why it demands
so much memory.

**LoRA (Low-Rank Adaptation).** Instead of directly updating a large weight matrix `W`, LoRA
freezes `W` completely and adds a small correction built from two much smaller matrices, `A` and
`B`, where the "rank" `r` connecting them is a small number, like 4, 8, or 16, far smaller than
the matrix's actual dimensions. The adapted weight used at inference is effectively `W + B*A`
(scaled by a small factor); only `A` and `B` get trained. Because `r` is small, `A` and `B`
together hold vastly fewer numbers than `W` itself, often under 1 percent of the original
parameter count for that layer. That's the direct reason LoRA training needs so much less memory:
far fewer trainable parameters means far smaller gradients and optimizer state. It's also why
LoRA is comparatively safe against "forgetting" what the pretrained model already does well: the
original weights literally never change, only a small correction sits on top of them.

**Up-block-only fine-tuning** is a different, blunter way to reduce cost: instead of any
low-rank decomposition trick, simply pick specific *whole* layers, IDM-VTON's own approach fine-
tunes only the attention layers within TryonNet's up-blocks (the decoder half, from Lesson 4),
and fully fine-tune just those, leaving every other layer, including the entire encoder half and
the bottleneck, frozen. Since those chosen layers are a small fraction of the network's total
parameters, the memory savings and reduced forgetting risk are conceptually similar to LoRA's
benefits, just achieved by restricting *which* layers are allowed to move at all, rather than by
decomposing the updates mathematically.

**Why the IDM-VTON authors used lightweight fine-tuning for some scenarios.** Their paper frames
this as a *customization* protocol: adapting an already strong pretrained model to a new, narrow
situation using a small amount of extra data, without redoing the expensive pretraining that
produced its general try-on ability in the first place. Whenever you have limited data and
limited compute but want to keep almost everything the base model already learned, lightweight
fine-tuning of one of these two forms is the natural choice, and it's exactly the situation you're
in for this thesis.

**What actually changes inside the model when you fine-tune.** Only the deliberately chosen
subset moves: either the small LoRA matrices, or the specific up-block attention layers. Every
other weight in the entire multi-billion-parameter system stays bit-for-bit identical to the
pretrained checkpoint. Whatever behavior change you observe comes entirely from that small,
chosen slice.

**What it means if fine-tuning doesn't improve results.** Not project failure. It can mean
several different, individually informative things: the chosen fine-tuning target (which layers,
what rank) might not be the right lever for the failure mode you actually care about; your
fine-tuning data might be too small or not diverse enough to shift behavior meaningfully; the
pretrained model might already be close to a performance ceiling on your specific domain; or your
evaluation metric might simply not be sensitive to the kind of quality difference the fine-tuning
actually produced, a point that connects directly to Lesson 8. Figuring out *which* of these is
happening, rather than just reporting "it didn't help," is itself real analytical work.

**Comprehension check, Lesson 6**

24. In your own words, what is the training objective actually teaching the network to do?
25. What's normally frozen during training, and why those specific components?
26. Explain LoRA's core trick, freezing `W` and adding `B*A`, without looking back. Why does a
    small rank `r` translate directly into memory savings?
27. What's the actual mechanical difference between LoRA and up-block-only fine-tuning? They
    both reduce cost, but not the same way. Be specific.
28. If your fine-tuned model doesn't beat the pretrained baseline, list three genuinely different
    possible explanations, not just "it didn't work."

---

## Lesson 7: The VITON-HD dataset, what one training sample actually is

**One sample consists of:**

- **Person image**: a real photo of a real person actually wearing a specific garment. This
  serves two roles at once: it's the source used to derive the agnostic input (Lesson 2), *and*
  it's the ground-truth target the model is trained to reconstruct.
- **Garment image**: a separate, clean, flat or in-shop photo of that exact same garment, worn
  by nobody, the reference the model has to bring into the generation.
- **Agnostic mask / agnostic representation**: in VITON-HD, precomputed and shipped with the
  dataset, derived from the person image via human parsing.
- **DensePose map**: also precomputed and shipped, giving the dense body-surface correspondence
  for that exact person image.
- **Ground truth**: this is the *same* person image described above. Because the dataset is
  paired, we already know what "this person wearing this garment" looks like in reality; we're
  teaching the model to reconstruct it from the agnostic input plus the garment.

**How they relate:** the person/ground-truth image, the agnostic mask/representation, and the
DensePose map all describe the *same* underlying photo, decomposed into complementary pieces:
what's given, what's hidden and needs generating, and what body geometry underlies it. The
garment image is a separate photo of the same clothing item, shown outside that specific scene.

**How one sample flows through training**, tying directly back to Lesson 6's loss:

```
person/ground-truth image --VAE encode--> ground-truth latent
                                                |
random timestep t + random noise  ---------->  noisy latent (mix of ground-truth latent and noise, per t)
                                                |
agnostic representation + DensePose map  ---->  encoded, aligned conditioning input
                                                |
garment image --------------------------------> GarmentNet features + IP-Adapter embedding + caption
                                                |
                          TryonNet(noisy latent, t, agnostic+pose conditioning, garment conditioning)
                                                |
                                        predicted noise
                                                |
              loss = difference between predicted noise and the actual noise added
                                                |
                          backpropagation updates only the trainable parameters
                     (all of TryonNet/GarmentNet/IP-Adapter for full fine-tune,
                      or just the chosen LoRA/up-block subset for lightweight fine-tune)
```

**Comprehension check, Lesson 7**

29. What are the five pieces that make up one VITON-HD sample, and what role does each play?
30. Why is the "ground truth" for this task simply the same photo as the person image, rather
    than something separately collected?
31. Walk through the training data flow diagram from memory. At which point does the loss
    actually get computed, and against what two things is it comparing?
32. If VITON-HD didn't ship precomputed agnostic masks and DensePose maps, what would you have
    to do differently before training could even start?

---

## Lesson 8: Evaluating Virtual Try-On, and why the choice of metric matters

**SSIM (Structural Similarity Index Measure).** Compares two images, a generated result and its
matching ground truth, by examining local patches and combining luminance, contrast, and
structural pattern similarity into one score, roughly 0 to 1, where 1 is identical. It's a
**full-reference** metric: it needs a real matching ground-truth image to compare against, which
is exactly why it only makes sense on VITON-HD's paired test set, not on arbitrary real user
photos, where no "correct" answer exists to compare to.

*Strength:* cheap, standard across the try-on literature, so your numbers are comparable to
published results. *Weakness:* it's a fairly low-level statistic. A garment with the wrong logo
but similar overall texture and color can still score reasonably well, even though a human would
immediately flag it as wrong, and SSIM can also be misleadingly sensitive to tiny pixel shifts a
human wouldn't even notice.

**LPIPS (Learned Perceptual Image Patch Similarity).** Instead of a hand-built formula, LPIPS
compares two images using the internal features of a pretrained deep network, at several layers,
and measures distance in that learned feature space. Because the network's features were trained
to correlate with human perceptual judgments, LPIPS tends to track what a human would actually
call "similar-looking" better than SSIM, especially for texture and style. Lower LPIPS means more
similar, means better. It's still full-reference, same paired-data requirement as SSIM.

**Why a metric can improve while visual quality, as a human judges it, actually gets worse.**
This is a real and well-documented risk, because a metric is a proxy, not the thing you actually
care about, and different failure modes fool different proxies differently. For example: a model
might learn to produce slightly blurrier, "safer" output that reduces pixel-level SSIM error
simply by avoiding committing to sharp, possibly-wrong detail, while a human clearly prefers a
sharper result even if it's not perfectly aligned. Or a model might overfit to whatever lighting
and pose conditions dominate the paired test set, improving its score there while generalizing
worse to the varied real photos it will actually see, a case of the metric measuring the wrong
distribution. This is exactly why relying on a single automatic number is risky, and why
qualitative human evaluation is a check, not a nice-to-have extra.

**CLIP-based metrics, when relevant.** These embed a generated image and a reference, either the
ground truth or even just a text description, using CLIP's image and text encoders, and measure
cosine similarity between the embeddings. This captures semantic, high-level similarity, "does
this look like the same general garment and style," rather than pixel-exact structure, and it's
one of the few useful signals you can apply to *unpaired* data, where no exact ground-truth photo
exists, which matters directly for evaluating on real user photos rather than only the paired
benchmark.

**Human/qualitative evaluation.** A person, ideally more than one, looking at results against a
structured checklist, not just "does it look okay": does the pattern/logo survive intact, is the
fit physically plausible for the pose, are there visible artifacts (warped hands, blurred face,
garment bleeding into skin), is color accurate, is the background undisturbed. Structuring it as
a fixed rubric applied consistently is what turns this into a methodology instead of a vibe.

**What should be primary versus optional for your thesis.** SSIM and LPIPS on VITON-HD's held-
out paired test set should be your primary quantitative pair, because they're standard, meaning
comparable to published numbers including IDM-VTON's own, and because you genuinely have ground
truth there. A structured qualitative comparison, on both the paired test set and your own
unpaired catalog images, should be a required second pillar, not optional, precisely because of
the risk above; your thesis should explicitly discuss any case where the two disagree. A CLIP-
based similarity metric on unpaired data is a reasonable optional addition, useful as a second
unpaired signal, but shouldn't carry as much weight as SSIM/LPIPS plus structured qualitative
review.

**Comprehension check, Lesson 8**

33. Why can SSIM and LPIPS only be computed on the paired VITON-HD test set, and not on an
    arbitrary photo a real user uploads?
34. What does LPIPS measure differently from SSIM, and why does that make it track human
    judgment better in many cases?
35. Give your own concrete example, different from the ones above, of a way a model could score
    better on SSIM while actually looking worse to a person.
36. Which metric would you reach for to compare results on real, unpaired user photos, and why?
37. Explain why your thesis needs both a quantitative table and a structured qualitative
    comparison, not just one or the other.

---

## Lesson 9: Comparing baseline versus fine-tuned, like an actual experiment

**Why a systematic comparison beats showing a few nice pictures.** A handful of hand-picked
"good" examples are subject to selection bias: you, consciously or not, choose the examples that
make the system look good, and they tell you nothing about how often it fails or on what kinds
of input, because they have no denominator. A systematic evaluation over a fixed, sufficiently
large test set gives you a rate or an average, something far more informative and far harder to
have cherry-picked, especially if the test set and metrics were fixed *before* you looked at
results, rather than chosen afterward to flatter whatever came out.

**What makes a fair comparison.** Both models, pretrained baseline and your adapted version,
must be evaluated on the exact same test inputs, the exact same preprocessing, the exact same
metric code, and ideally the exact same random seeds for any stochastic step (like the initial
noise used to start diffusion sampling), so any score difference can be attributed to the model
itself, not to incidental differences in how each was tested.

**Why the test set must stay unseen during training, and what data leakage means here.** If any
image, or worse, any image of the same specific garment or person, that appears in your test set
was also used in training, then a model that partially memorized training examples could score
well without having learned anything that generalizes, giving you a falsely optimistic result.
This is **data leakage**: information from the evaluation set improperly influencing training.
It's one of the most common ways an ML experiment's results become untrustworthy. This is exactly
why you should use VITON-HD's own official train/test split as given, rather than re-splitting it
yourself.

**Why reproducibility matters.** If nobody, including your lecturer, or you yourself in six
months, can rerun your exact experiment and get the same or a statistically equivalent result,
your reported numbers are closer to an anecdote than evidence. Concretely, this means recording
and being able to state your exact model checkpoint, dataset version and split, preprocessing
steps, random seeds, and evaluation code, so the Model A versus Model B comparison is something
you can genuinely stand behind if asked to redo it.

**Comprehension check, Lesson 9**

38. Why is "here are five good-looking examples" weaker evidence than a metric table over a
    fixed test set, even if the five examples are completely real and unedited?
39. Name the specific things that must be held identical between evaluating Model A and Model B
    for the comparison to be considered fair.
40. Explain data leakage in this specific context, using the words "train," "test," and
    "generalize."
41. What would you need to write down about your setup for someone else to be able to reproduce
    your exact comparison?

---

## Lesson 10: Training-time preprocessing versus real-user inference

**Training-time preprocessing.** For VITON-HD, the DensePose maps and agnostic masks are
precomputed and shipped with the dataset. During training, you load them directly from disk;
someone already ran the pose/parsing models once, offline, over the whole fixed dataset.

**Real-user inference preprocessing.** A real user only ever provides a plain photo, with
nothing precomputed attached. So at inference time, *your own live system*, not the dataset, has
to compute pose, parsing, and DensePose itself, on the fly, for whatever photo just arrived. This
means your deployed system needs the actual pose estimation, human parsing, and DensePose models
installed and running as part of the live request path, not just as a one-time offline dataset-
preparation script. This is the exact risk flagged earlier: the generative model itself might
work perfectly, but if this live preprocessing stack isn't wired up correctly, users get nothing
usable at all. It deserves its own dedicated testing, separate from testing the generative model
in isolation.

**The full inference pipeline, step by step:**

```
1. User uploads a person photo.
2. Human parsing model runs on it -> segmentation map (hair, skin, upper-clothing, background...).
3. Pose/DensePose model runs on it -> pose keypoints and/or dense body-surface map.
4. Using the parsing map, the target clothing region is located and blanked out; combined with
   the pose/DensePose info, this builds the agnostic representation + mask, live, the same
   structure VITON-HD ships precomputed, just computed now instead of loaded from disk.
5. The chosen garment image is processed by GarmentNet / IP-Adapter / captioning, same as training.
6. TryonNet, conditioned on the agnostic representation, pose info, and garment conditioning,
   runs the iterative denoising process starting from random noise (no ground truth exists here,
   unlike training).
7. The VAE decoder turns the final clean latent into the generated try-on image, returned to the
   user.
```

**Which pieces are pretrained models, used as-is, and why.** The human parsing model, the
pose/DensePose model, the VAE, the CLIP-style encoders, and SDXL's own base weights inside
TryonNet/GarmentNet are all frozen, pretrained components, because each solves a well-established,
general-purpose subproblem, extracting body structure, compressing images, embedding images and
text, that doesn't need to be fashion-specific and already has strong, freely available
pretrained solutions. Only the try-on-specific coupling between garment and body is what IDM-
VTON's own training, and your lightweight fine-tuning on top of it, is actually responsible for.

**Comprehension check, Lesson 10**

42. What's the one-sentence difference between training-time and inference-time preprocessing?
43. Why can't a real deployed system just rely on VITON-HD's precomputed masks and DensePose maps?
44. Walk through the seven-step inference pipeline from memory. Which step has no equivalent
    during training, and why?
45. Name the pretrained, frozen components in this pipeline and explain, for each, why it doesn't
    need to be fashion-specific.

---

## Lesson 11: Measuring your own hardware, not trusting anyone else's numbers

This lesson is about *how*, not about specific numbers, because your specific numbers depend on
your specific hardware, batch size, and resolution, which nobody else can hand you accurately.

**VRAM usage.** In PyTorch, `torch.cuda.memory_allocated()` reports currently allocated memory,
and `torch.cuda.max_memory_allocated()` reports the peak seen so far; reset the peak counter with
`torch.cuda.reset_peak_memory_stats()` right before the specific operation you want to measure, so
earlier setup work doesn't pollute the number. Run one representative training step and one
representative inference call, measured separately with a reset in between, to get real numbers
for your exact setup. Cross-check with `nvidia-smi`, run periodically while the job executes, for
a system-wide view, since PyTorch's own allocator can hold memory in ways that differ slightly
from raw CUDA-level accounting.

**GPU utilization.** `nvidia-smi`, or more detailed tools like `nvidia-smi dmon` or `nvtop`,
report a percentage for how busy the GPU's compute cores are over time. Large gaps near 0 percent
during training usually mean a bottleneck elsewhere, slow data loading, too few parallel loading
workers, or too small a batch size to keep the GPU fed, all fixable without touching the model
itself, and worth knowing because fixing them can shrink real training time for free.

**Inference time.** Wrap the actual model call, not surrounding data loading or plotting code,
with timestamps before and after. Discard the first call or two as "warm-up," since the first run
after loading a model onto the GPU is often slower due to one-time CUDA kernel compilation, and
average over several repeated calls, since GPU timing naturally has run-to-run variance.

**Training step time and epoch time.** Time a small fixed number of steps, say 20 to 50 (again,
discard the first one or two as warm-up), then divide total elapsed time by steps timed for an
average seconds-per-step. Multiply that by (training set size divided by batch size) to estimate
one epoch's wall-clock time, then multiply by planned epochs for a total time estimate, before
committing to a long unattended run.

**Throughput**, samples processed per second, is just batch size divided by average step time. A
single number useful for comparing different batch sizes or hardware choices on equal footing.

**Checkpoint size.** Just check the file size on disk (`ls -la` or your OS's file browser) after
saving. A LoRA checkpoint should be dramatically smaller than a full fine-tune checkpoint, since
you're saving only the small adapted parameters rather than the entire multi-billion-parameter
model, a concrete, checkable consequence of everything in Lesson 6.

**The common thread:** measure your own actual setup with these specific tools. Don't trust any
number, including any estimate I've given you earlier in this project, that came from someone
else's hardware, library version, batch size, or resolution, because all of those change the
result materially.

**Comprehension check, Lesson 11**

46. Name the specific PyTorch call you'd use to find the peak VRAM used by one training step, and
    explain why you'd reset the peak counter first.
47. If `nvidia-smi` shows your GPU sitting at 15 percent utilization during training, what would
    you suspect, and what would you check first?
48. Describe, step by step, how you'd estimate the total wall-clock time for training 10 epochs,
    using only a short trial run.
49. Why should a LoRA checkpoint's file size be dramatically smaller than a full fine-tune
    checkpoint? Connect this back to Lesson 6.

---

## Lesson 12: Thinking like a researcher, not a repository runner

**Research question.** A specific, answerable question, not a vague goal.

- Weak: "Can virtual try-on work for fashion e-commerce?"
- Strong: "Does lightweight fine-tuning of IDM-VTON's up-block attention layers on VITON-HD
  improve garment fidelity, measured by SSIM and LPIPS, compared to the unmodified pretrained
  model, for upper-body garments?"

The strong version names the method, the data, the metric, and the scope, which is exactly what
makes it answerable with an actual experiment instead of an opinion.

**Hypothesis.** Your best-guess, falsifiable prediction, stated *before* running the experiment.
For example: "I expect fine-tuning to improve LPIPS specifically, because the base model was
trained on studio photography that differs from our catalog's photography style, and a small
domain-shift correction should help texture fidelity." Stating this in advance matters because it
turns your later result into a genuine test of an idea, rather than a story invented afterward to
fit whatever number came out.

**Baseline.** The reference point everything else is compared against, here, the unmodified
pretrained model evaluated under identical conditions. Without one, a number like "SSIM is 0.87"
means nothing; you have no way to say if that's good, bad, or an improvement over anything.

**Experiment.** The concrete, controlled procedure producing evidence for or against your
hypothesis: a specific model, specific data, specific metric, run under conditions fixed and
precise enough that someone else could redo it.

**Ablation study.** A follow-up experiment where you deliberately remove or change exactly one
piece of your method, to isolate what that piece actually contributes. For example: compare up-
block-only fine-tuning against full LoRA fine-tuning, otherwise identical, to see whether LoRA's
extra trainable capacity earns its cost; or compare training with versus without the text-caption
conditioning, to see how much that input actually matters. Ablations are what let you say "the
improvement comes specifically from X," instead of just "something I changed made a difference."

**Failure analysis.** After the quantitative results, actually look at where and how the model
still fails, and categorize the failure types you observe, poor logo preservation, mishandled
occlusion by hair, incorrect shoulder fit, whatever actually shows up, rather than reporting only
an aggregate score. This is often the most interesting and most defensible part of an applied ML
thesis, because it demonstrates genuine understanding of the system's limits, not just its
average performance, and it's the part that gives you honest, well-reasoned answers ready for a
lecturer's "why did it fail here."

**Putting it together**, revisiting your own bad-versus-better framing from before: "IDM-VTON
looks good, so my project works" has no research question, no baseline, no controlled comparison,
nothing falsifiable in it. "I established a pretrained baseline, adapted the model under a
controlled experimental setup, evaluated both models using the same unseen test set, and analyzed
whether the adaptation improved performance" names every piece above, baseline, controlled
experiment, evaluation, and implicitly, failure analysis in the word "analyzed." That sentence is
already close to a thesis abstract.

**Comprehension check, Lesson 12**

50. Rewrite this weak research question into a strong one: "Does fine-tuning help virtual
    try-on?" Make it as specific as the SSIM/LPIPS example above.
51. What's the actual difference between a hypothesis and a research question? Why state both,
    and why state the hypothesis *before* running the experiment?
52. Design one concrete ablation study for the try-on fine-tuning work, different from the two
    examples given, and explain exactly what it would isolate.
53. Why is failure analysis often the most defensible part of a thesis like this, rather than
    just a footnote after the main results?

---

## Final self-check across the whole document

Before you come back to discuss this, try answering these without flipping back through the
lessons:

- Trace the complete path of information from a person's uploaded photo to the final generated
  image, naming every pretrained model involved and what each one contributes.
- Explain, end to end, why LoRA or up-block-only fine-tuning is even possible here, connecting
  frozen weights, trainable subsets, and what "customization" means in the original paper's own
  terms.
- If someone asked you "what did you actually build, versus what did you just use," what's your
  honest answer, component by component?

Bring your notes and your answers back, and we'll go through where your understanding is solid
and where it needs another pass, lesson by lesson, before touching any implementation.
