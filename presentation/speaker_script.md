# Speaker script - From Earth Observation to Onboard Crop Masks

**Estimated duration:** 12-15 minutes

## Slide 1 - Title

Good morning. My project asks a practical question: can we transfer the knowledge of a large multispectral Earth-observation model into a compact RGB model that can eventually run on an embedded flight computer? I will take you from the physical signal captured by a satellite, through the teacher-and-student learning pipeline, to what still needs to be demonstrated for deployment.

## Slide 2 - Problem

The best ground information cannot simply fly unchanged. Our strongest model uses near-infrared, or NIR, information and has over 300 million parameters. The flight camera, however, provides standard RGB, and the intended STM32 target has very limited memory and no GPU. So the central research question is: how much of that NIR-informed teacher can an RGB model retain while remaining small enough for onboard inference?

## Slide 3 - Plan

The argument follows the chain from signal to decision. First, I explain why crop mapping is not just image classification. Then I introduce the data and the NIR baseline. After that, I present the large teacher, the small RGB students, and the distillation results. I finish with the tests required before making a real flight-readiness claim.

## Slide 4 - Optical Earth observation

An optical sensor does not directly observe the crop class. It measures radiance after sunlight interacts with the surface, the atmosphere, the optics, and the detector. Surface-reflectance processing reduces unwanted variation from illumination and atmosphere, but it does not create a label. Crop mapping is therefore a semantic-segmentation task: we must make a crop-versus-non-crop decision for every pixel.

## Slide 5 - Why vegetation indices work

The spectral curve explains why NIR is so valuable. Chlorophyll absorbs mainly blue and red light, while leaves reflect green, which gives vegetation its visible colour. More importantly, leaf structure creates a sharp red edge and strong near-infrared reflectance. This extra contrast is the basis for vegetation indices, and it is information that a normal RGB camera does not directly measure.

## Slide 6 - Dataset

Each example combines Landsat Collection 2 Level 2 surface reflectance from three dates with the ESA WorldCover 2021 cropland label. Cloud and no-data pixels are coded as 255 and excluded from the loss. For alignment, RGB is averaged to the project grid, while categorical labels are resampled with nearest neighbour. The important point is that the teacher and student see geometrically aligned examples, but different spectral inputs.

## Slide 7 - Geographic split

The dataset contains 684 RGB frames from 229 unique sites across 28 region groups. The split is blocked by site: 159 sites for training, 35 for validation, and 35 for testing. This matters because neighbouring tiles can look very similar. A site-separated split gives a more honest measure of whether the model transfers across locations rather than memorising one area.

## Slide 8 - Balance and radiometry

There are two important controls before interpreting performance. First, many samples are nearly empty or nearly all crop, so accuracy alone can be misleading. I therefore focus on crop IoU, precision, and recall. Second, the prepared teacher tiles show substantial NIR saturation. That needs an explicit radiometric audit, because not every model change should be attributed to vegetation physics if scaling may also contribute.

## Slide 9 - Classical NDVI baseline

NDVI is the standard, transparent baseline. It compares NIR and red reflectance, and a threshold can produce a vegetation mask. But one threshold is not universal: soil, water, seasonality, and mixed pixels all affect it. More fundamentally, vegetation is not identical to cultivated land. And because Gecko supplies RGB only, NDVI and similar NIR-based indices cannot be calculated onboard. The RGB model must learn from visible colour and spatial context instead.

## Slide 10 - Target flight computer

The deployment target is the STM32H7. It has an Arm Cortex-M7 core, roughly 1.4 megabytes of SRAM, and no GPU or operating system. The project target is below one million parameters, approximately one megabyte of INT8 weights before accounting for activations. This changes how we choose a model: accuracy is necessary, but so are activation memory, supported operations, and tile latency.

## Slide 11 - Pipeline

The proposed solution separates what happens on the ground from what happens in flight. On the ground, a large multispectral teacher produces accurate masks and soft confidence maps. Small RGB students learn from the labels and, through distillation, from those soft teacher probabilities. For flight, the final candidate must be sensor-simulated, quantized to INT8, tiled, and benchmarked on the actual microcontroller.

## Slide 12 - Prithvi teacher

Prithvi provides the teacher representation. It is a 306.8-million-parameter transformer that relates image patches over a broad spatial context, while its decoder restores a dense segmentation mask. The original model was pretrained on six-band HLS sequences. Here, it is adapted to one date and the blue, green, red, and NIR bands. So this is task adaptation, not a claim that the base model was pretrained on the final crop-mapping task.

## Slide 13 - Teacher performance

This establishes the proof-of-concept ceiling. The selected teacher reaches 81.9 percent mean IoU and 76.4 percent crop IoU, with 88.8 percent crop precision. It was trained on 546 pairs and validated on 138 pairs, with model selection based on crop IoU. These numbers are not the onboard result; they tell us what rich spectral information and a large model can achieve on the ground.

## Slide 14 - Teacher maps

These examples show why the teacher score is meaningful. Across three very different regions, the predicted masks retain much of the field geometry visible in the WorldCover ground truth. The error maps show that mistakes remain, especially around ambiguous boundaries and local variation. Still, the teacher produces spatially coherent crop masks that are useful both as a performance ceiling and as a source of soft supervision.

## Slide 15 - NIR ablation

Before training RGB students, I quantify the information gap directly. I keep the trained teacher weights fixed and replace NIR with its mean value. Crop IoU falls by 11.9 points, and crop recall falls by 11.4 points. This is a sensitivity test, not an RGB retraining experiment. Its message is clear: NIR contains material information. Distillation may transfer visible correlates of that information, but it cannot physically reconstruct an NIR measurement.

## Slide 16 - Caching teacher supervision

To make distillation practical, the teacher outputs are cached as compact soft maps. Each pixel stores crop probability rather than only a hard zero-or-one label. The maps are then reprojected exactly to the RGB frame geometry: coordinate system, transform, width, and height. There are 580 train-and-validation maps; the test split remains ground-truth-only. That separation helps prevent teacher outputs from contaminating final evaluation.

## Slide 17 - Student candidates

I compare two RGB-only candidates. Mobile U-Net combines efficient MobileNetV3 features with skip connections, which can help recover boundaries. SegFormer-B0-style uses multi-scale attention and may better capture field layout and longer-range context. They have different risks for deployment: U-Net decoder activations may use more memory, while transformer-style operators may be harder to support in an MCU toolchain. So architecture selection remains a hardware-and-accuracy decision.

## Slide 18 - Distillation objective

The loss combines supervised learning and knowledge distillation. Cross-entropy plus Dice keeps each student tied to the WorldCover map. The KL term asks the student confidence map to resemble the teacher's soft output. Invalid pixels are ignored by both terms. The controlled comparison is deliberately simple: raw RGB uses labels only; distilled RGB adds teacher probabilities; degraded RGB will add sensor simulation. Teacher agreement measures imitation, while ground-truth IoU measures accuracy, and they must not be confused.

## Slide 19 - Distillation result

This is the main learning result. On the same site-separated split and over the same 50-epoch horizon, distillation improves both students by ten crop-IoU points. Mobile U-Net rises from 60 to 70 percent, and SegFormer rises from 63 to 73 percent. In relative terms, those are improvements of 16.7 and 15.9 percent. The trajectories also show that the gain is sustained, rather than being a one-epoch fluctuation.

## Slide 20 - Student masks

The map examples complement the aggregate score. Both students retain between 82 and 90 percent overlap with the teacher across the illustrated regions. They preserve much of the broad field structure, although local boundaries and difficult areas still differ. Again, this overlap is useful evidence that distillation transfers teacher behaviour, but it is not a substitute for evaluating against the ground-truth crop mask.

## Slide 21 - Honest interpretation

Putting the evidence together: the teacher reaches 76.4 percent crop IoU; removing NIR reduces it to 64.5 percent; and distillation raises the two RGB students from 60 and 63 percent to 70 and 73 percent. This supports transfer as a plausible approach, but it does not yet prove flight performance. Checkpoints should be selected using locked validation crop IoU, then reported once on the untouched test set, ideally over multiple random seeds.

## Slide 22 - What comes next

The next stage has two gates. First, calibrate the degradation model: measure the RGB response, gain, gamma, point-spread function, ground sampling distance, noise, clipping, quantization, and JPEG 2000 effects. Second, benchmark the candidates on STM32H7 using supported INT8 operators and overlapping tiles. We must measure peak SRAM, seam error, tile latency, and full-frame latency. There is also a configuration detail to resolve: current artifacts use 43 metres, while Gecko lists 39 metres at 500 kilometres, so the final sensor assumptions must be frozen after measurement.

## Slide 23 - Conclusion

To conclude, the transfer path is established. We have a site-separated global crop-mapping dataset, a Prithvi teacher at 76.4 percent crop IoU, a measured 11.9-point sensitivity to NIR, aligned soft supervision for RGB training, and two compact student designs with substantial distillation gains. The remaining claim is measurable rather than vague: validate sensor degradation, quantize the models, and benchmark them on the real STM32H7. The model is useful only when spectral transfer, geometric accuracy, and embedded cost are validated together. Thank you - I welcome your questions.
