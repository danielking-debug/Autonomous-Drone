# Automou Research Findings

## Working Research Title

**Geometry-Aware Synthetic Data Generation for Monocular Obstacle Detection and Spatial Localisation in Autonomous UAV Navigation**

## 1. Research Motivation

Autonomous UAV navigation requires a vehicle to identify obstacles and estimate their positions relative to its camera or body.

Monocular cameras are attractive because they are relatively lightweight and inexpensive. However, estimating spatial information from a single camera introduces challenges, particularly when object appearance, viewpoint, and distance change.

Automou investigated geometry-aware synthetic data generation and YOLO-based object detection as components of a monocular UAV perception system.

## 2. Research Question

Can geometry-aware synthetic training data improve obstacle detection and support spatial localisation using a monocular camera on a simulated UAV?

## 3. Experimental Environment

Experiments used PX4 Software-in-the-Loop (SITL) and Gazebo Sim with a simulated X500 monocular-camera vehicle.

The custom environment contains three obstacle classes:

| Class ID | Obstacle |
|---|---|
| 0 | Red cube |
| 1 | Blue cylinder |
| 2 | Green wall |

Camera configuration:

- Resolution: 1280 × 960
- Horizontal focal length: approximately 539.94 pixels
- Vertical focal length: approximately 539.94 pixels
- Principal point: (640, 480)
- Near clipping distance: 0.1 m

## 4. Geometry-Aware Synthetic Dataset Generation

A synthetic dataset-generation pipeline was developed using known Gazebo obstacle geometry and camera configuration.

The pipeline includes:

- Camera and obstacle pose information.
- Camera-coordinate transformations.
- Projection of obstacle geometry into image coordinates.
- Polygon-based bounding-box generation.
- Near-plane clipping.
- Multiple camera viewpoints.
- Automated label generation.
- Image and annotation validation.

A dataset capture run covering 150 viewpoints was completed.

The dataset-generation implementation and captured assets are stored under:

`experiments/yolo/dataset_generation/`

The scale-augmented dataset configuration is particularly important:

`experiments/yolo/dataset_generation/dataset_scale_augmented/data.yaml`

## 5. YOLO Training Results

The recorded final-epoch validation metrics were:

| Experiment | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Baseline | 98.96% | 94.90% | 100.00% | 84.55% |
| Polygon corrected | 97.86% | 95.69% | 99.40% | 91.66% |
| Polygon corrected + scale augmentation | 99.26% | 99.96% | 100.00% | 91.75% |
| Red cube expansion | 95.33% | 94.63% | 96.01% | 84.94% |
| Targeted red cube expansion | 99.26% | 97.25% | 100.00% | 87.61% |

The polygon-corrected, scale-augmented experiment achieved the highest recorded mAP50-95 among these configurations.

This suggests that geometry-corrected annotations combined with scale augmentation were promising within the tested validation setup.

These are validation metrics, not proof of generalisation to unseen environments. The independence of training and validation viewpoints must be verified before making stronger claims.

## 6. Multi-View Spatial Validation

A recorded experiment used five viewpoints and 150 frames.

Configuration:

- Model: `polygon_corrected_scale_augmented_10_epochs`
- Confidence threshold: 0.20
- Image size: 416
- Viewpoints: B, C, D, E, F
- Frames per viewpoint: 30
- Total frames: 150

### Red cube

| Metric | Result |
|---|---:|
| Detections | 150/150 |
| Bearing MAE | 0.4673° |
| Distance MAE | 0.3348 m |
| Distance bias | -0.3348 m |
| Distance RMSE | 0.3362 m |

The negative distance bias indicates systematic distance underestimation under the experiment's error convention.

### Green wall

| Metric | Result |
|---|---:|
| Detections | 60/150 |
| Bearing MAE on detected frames | 13.81° |
| Distance estimate | Not available |

### Blue cylinder

No detections were recorded in this experiment.

**Important:** The detection frequencies above use all 150 frames as the denominator. The experiment did not apply a geometric visibility filter. Some obstacles were outside the camera's field of view. These figures must not be presented as visibility-adjusted detection accuracy.

## 7. Important Research Observations

### 7.1 Detection and localisation are separate problems

A detector can identify an object without accurately estimating its distance.

The red-cube experiment demonstrated consistent detection, but distance estimation retained measurable systematic error.

### 7.2 Geometry can support automated annotation

Known obstacle geometry and camera pose provide a method for generating synthetic training labels without manually annotating every image.

The accuracy of those labels depends on correct coordinate transformations, camera calibration, clipping, and projection.

### 7.3 Performance varies between obstacle classes

The recorded experiment showed substantial differences between the three obstacle classes.

This highlights the importance of per-class evaluation and visibility-aware metrics.

### 7.4 Simulation metrics are not real-world performance metrics

High validation scores on synthetic data do not establish equivalent performance in real environments.

## 8. Research Limitations

The current experimental evidence has several limitations:

1. The environment contains only three obstacle geometries.
2. The independence of training and validation viewpoints requires verification.
3. Detection frequencies are not visibility-adjusted.
4. Recorded spatial localisation results are strongest for the red cube.
5. Distance estimates exhibit systematic bias.
6. Real-world camera performance has not been evaluated.
7. Sim-to-real generalisation has not been established.
8. Repeated independent trials and uncertainty analysis are still needed.

## 9. Preliminary Conclusion

The experiments demonstrate a working geometry-aware synthetic data-generation pipeline and a YOLO-based monocular obstacle perception system in simulation.

The recorded results suggest that polygon-corrected annotations combined with scale augmentation can improve validation performance within the tested dataset.

The spatial localisation experiment also demonstrates that monocular obstacle localisation is feasible for the tested red-cube scenario, although systematic distance error remains.

Further independent evaluation is required before claiming general performance improvements or real-world applicability.

## 10. Potential Research Contribution

The most promising research direction is the investigation of how geometry-aware synthetic annotation affects monocular obstacle detection and spatial localisation.

A defensible contribution would require:

- Independent training and evaluation viewpoints.
- Visibility-aware detection metrics.
- Controlled comparisons between annotation methods.
- Multi-range spatial localisation experiments.
- Per-class evaluation.
- Reproducible training and evaluation configurations.
- Clear analysis of localisation error and uncertainty.
