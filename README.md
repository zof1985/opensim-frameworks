# opensim-frameworks

`opensim-frameworks` is a Python package that extends
[OpenSim](https://opensim.stanford.edu/) with anthropometric models, adjustable
indoor-cycling equipment, model composition, and visualization and export
tools.

## Features

- **`User`**: full-body OpenSim model based on the Rajagopal-Lai-Uhlrich 2023
  model and scaled using ANSUR II anthropometric references. It exposes
  measurements, joint centres, markers, and explicit measurement and posture
  setters.
- **`Bike`**: adjustable indoor-cycling bike model with rider fitting, pedals,
  handlebar, screen and support, and a rounded, tapered saddle.
- **STEP import**: converts STEP geometry into OpenSim bodies and VTP meshes,
  using material densities and colours when available.
- **`Framework`**: named container for separate OpenSim models, with composite
  snapshots and couplings for simulation or standalone model creation.
- **SymPy models**: a separate OpenSim-binding-independent namespace for model
  components, state histories, ensemble composition, and XML interchange.
- **Physical tools**: reusable `Tool` components, including rotating `Pulley`
  bodies and elastic `Cable` paths routed over pulleys.
- **Visualization**: `FrameworkViewer` and `VTKVisualizer` display models. The
  interactive player supports `.mot` and `.sto` motions; export tools save SVG
  snapshots and MP4 animations.
- **Portable viewer**: export a self-contained Windows `.exe` player with a
  startup splash screen while the scene loads.

## Architecture

The package separates models, composition, and visualization:

```text
src/opensim_frameworks/
├── models/
│   ├── user/       User, ANSUR II references, scaling, and anatomical assets
│   └── equipment/
│       ├── equipment.py    Equipment, Screen, and STEP import
│       └── bike/           Parametric Bike and kinematic fitting
├── bodies/         Geometric primitives and OpenSim body builders
├── framework/      Model composition and couplings
├── tools/          Physical tools, pulleys, and routed cables
├── viewer/         VTK scene, player, off-screen animation, and SVG export
└── utils/
    ├── opensim.py    OpenSim, frame, and geometry utilities
    ├── geometry.py   Point clouds, mesh transforms, and line/surface geometry
    ├── step.py       STEP parsing, tessellation, and tree utilities
    └── constants.py Shared package constants

```

The public `opensim_frameworks` namespace exports the geometry helpers,
including cylinder fitting, line/plane projections and distances, and
transformation of attached mesh vertices into Ground or body-local
coordinates. `get_mesh_vertices_local()` returns points in the named body's
local frame.
`get_mesh_surface_in_ground()` selects mesh triangles aligned with an expected
Ground-space normal and returns their area-weighted center, normal, and
vertices. It can identify support planes on seats, backrests, and footrests.

`Model` is the package's OpenSim model base class; `User` and `Bike` derive
from it. Equipment that supports exercise simulation exposes
`simulate_kinematics`. `Framework` keeps its members as
separate models and builds a composite snapshot when simulation, coupling, or
visualization is needed. Framework couplings belong to the snapshot and do not
modify the source models. `FrameworkViewer` is the public facade for models and
frameworks; `VTKVisualizer` manages the VTK scene, and the interactive player
provides playback controls.

`Model.copy()` returns an independent model of the same Python type, including
its native state and Python attributes. `Framework.copy()` independently copies
its members, current composite state, couplings and recorded trajectories.
`copy.copy(framework)` retains its shallow-copy behavior. Model visualizer
windows are not copied; subclasses holding other non-copyable resources must
override `copy()`. Copying `Bike` and frameworks containing it is not supported
by this implementation.

The standalone SymPy-based package has been moved to
[SimBioPy](../simbiopy/README.md). Its source, dependencies, and tests are
maintained separately from this legacy OpenSim-backed repository.

### Chest-press fitting and simulation

Chest-press `fit_user` positions the user, initially places the right palm above the
handle centre at the enclosing-cylinder radius, fits the right arm, and closes
the fingers around the handle. The arm is mirrored to the left. The right
`RPALM` and left `LPALM` markers are then anchored to their respective handles
in the handles' local frames.

`simulate_kinematics` returns `(framework, handle_fit_log)`. Starting from the
zero-angle fit, it advances the right lever by `step_deg` until the right elbow
reaches 1 degree or less, then returns the lever to zero by replaying the
accepted concentric states in reverse. At each outward step it fits the right
arm, mirrors and adjusts the left arm to its palm anchor, closes the fingers,
and records the synchronized state. The default step is
1 degree; `concentric_duration_s` and `eccentric_duration_s` default to 1.5 s
and 2.5 s. State times follow a Beta(3, 5) concentric speed profile and a
zero-endpoint Gaussian eccentric speed profile. Generalized coordinate speeds
are recorded; accelerations are not.

Palm anchoring is best-effort: when the optimizer cannot keep `RPALM` or
`LPALM` at its original handle-relative point, the fit log records the residual
in millimetres, optimizer convergence status, and optimizer message. A step
that loses contact is not recorded; the eccentric phase returns from the last
accepted state.
A 1 mm residual tolerance controls the optimizer's early exit and whether the
diagnostic is informational or a warning; it is not a hard acceptance limit.
`handle_fit_log` also contains the Python warnings and enabled logging records
from fitting and arm mirroring, with their source locations. Captured warnings
are returned rather than displayed; native OpenSim output is not included.
Failures unrelated to anchor residuals, such as a failed handle fit or the
elbow not extending before the lever reaches its limit, still raise an
exception carrying the accumulated log.

`fit_handle` returns `(elbow_flexion, palm_position, messages)`; exceptions
expose messages collected so far as `handle_fit_log`. Its loss combines
weighted objectives for scapular retraction and depression, the
shoulder-elbow-wrist plane, neutral wrist deviation, forearm supination,
upper-arm rotation, palm-to-axis distance, shoulder-wrist/handle-axis distance,
knuckle alignment, and MCP endpoint limits.
Wrist extension is encouraged to at least 30 degrees.
The knuckle alignment is directed: the vector from the little-finger MCP to
the index MCP must point from handle endpoint 1 (lower Ground Z) toward
endpoint 2 (higher Ground Z).
The fit does not favor the palm being above or below the handle axis.
The objectives are continuous weighted penalties rather than hard acceptance
thresholds. Geometric loss components are public functions exported by the
`opensim_frameworks.models.equipment.handlefit` module, shared across equipment
models. The old ChestPress import path remains available as a compatibility
alias. Scapular contact and collision residuals are computed by
`User.scapular_fit_residuals`. The defaults keep most weights at 1.0; scapular
retraction and depression are weighted at 10.0, palm contact at 20.0, knuckle
alignment and endpoint limits at 10.0, and wrist deviation at 0.2. The weighted
residuals and squared contributions are included in the fitting log, including
when the optimizer reaches its iteration limit. The right arm and fingers are
mirrored to initialize the left side; the left palm anchor is then
independently fitted using the left arm, elbow, forearm, wrist, and
shoulder-girdle coordinates. Left finger articulation remains mirrored and is
not separately re-grasped.

## Requirements and installation

The project requires **Python 3.10 or later**. Using the models also requires
Python bindings for OpenSim that are compatible with the selected interpreter.
Check the OpenSim version in the target environment; the package does not
define a Python/OpenSim compatibility matrix.

The distribution name is `opensim-frameworks`; import the Python namespace as
`opensim_frameworks`.

Install the package with the OpenSim extra from a local repository checkout:

```powershell
python -m pip install -e ".[opensim]"
```

STEP import is optional and requires `pythonocc-core`. On Windows, install it
from conda-forge in the target environment:

```powershell
conda install -c conda-forge pythonocc-core
```

The `step` extra declares `pythonocc-core` for platforms where a compatible
pip distribution is available:

```powershell
python -m pip install -e ".[step]"
```

The `opensim` extra requires bindings that can be installed with `pip` in the
current environment. If OpenSim is managed by Conda or a separate
installation, use that environment and confirm that `import opensim` works
before importing `opensim_frameworks`. On Windows, the package prepares the
current Python environment's native-library paths before loading OpenSim.
Installing the base project does not install `pythonocc-core`; calls that
import STEP files explain how to add this optional dependency when it is absent.

The OpenSim model, ANSUR II data, and meshes used by `User` are included in the
package. `Bike` uses bundled primitives and meshes.

## Quick start

```python
from pathlib import Path

from opensim_frameworks import Bike, FrameworkViewer

# Create and fit the bike to the reference rider.
bike = Bike()
framework = bike.fit_user()
user = framework["user"]

print(user.height_cm, user.mass_kg)
print(bike.screen_center)  # World coordinates in mm.

viewer = FrameworkViewer(framework)
viewer.save_snapshot(path=Path("output") / "bike_user.svg")
```

If no user is passed to `fit_user()`, the method creates a male reference user
with a stature of **170 cm** and a mass of **70 kg**. The path passed to
`save_snapshot()` can be a string or `pathlib.Path`; destination directories
are created automatically.

## Anthropometric `User` model

```python
from pathlib import Path

from opensim_frameworks import User

user = User("F", height_cm=170.0, mass_kg=65.0)
user.set_left_arm_length(user.left_arm_length * 1.05)
user.set_neck_flexion(15.0)
output = Path("output")
output.mkdir(exist_ok=True)
user.to_osim(output / "user.osim")
```

The constructor accepts `gender` (`"M"` or `"F"`), `height_cm` or
`percentile` (default 50), an optional `mass_kg`, and optionally a path to an
alternative ANSUR II dataset. When `height_cm` is supplied, anthropometric
measurements are resolved from stature; otherwise, the requested percentile is
used. If `mass_kg` is omitted, the model's total mass is calibrated to the
weight resolved from ANSUR II. A stature outside the observed range can be
extrapolated and raises a `UserWarning`.

### Anthropometric scaling

With `height_cm`, each measurement is estimated using a per-measurement PCHIP
regression against ANSUR stature. The resulting empirical percentile is
informational and does not replace the requested height. Without `height_cm`,
the common percentile is calculated independently for each numeric
measurement; a single ANSUR subject is not selected. Each segment is scaled
using ANSUR measurements associated with its available axes, with the stature
ratio used for the remaining axes. After geometric scaling, body masses and
inertias are rescaled uniformly so the model's total mass matches `mass_kg` or
the weight resolved from ANSUR data. The maximum isometric force of every muscle
is then scaled with the size of the user, `F0 ~ V / L0` (Rajagopal et al. 2016,
[doi:10.1109/TBME.2016.2586891](https://doi.org/10.1109/TBME.2016.2586891)): the
muscle volume `V` is proportional to the volume of one lower limb,
`47 * mass_kg * height_m + 1285` cm3 (Handsfield et al. 2014,
[doi:10.1016/j.jbiomech.2013.12.002](https://doi.org/10.1016/j.jbiomech.2013.12.002));
the optimal fibre length `L0` (like the tendon slack length) is already scaled with
the segments. The reference is the subject of the generic model (75.337 kg,
1.70 m), so a lighter or smaller user has weaker muscles and a heavier or taller
one stronger muscles (a 56 kg, 150 cm woman about 0.78 times, a 110 kg, 205 cm man
about 1.38 times the forces of the generic model). `set_mass_kg()` rescales the
forces with the new volume. Sex, age and training are not modelled: they can be
applied on top as a factor on the forces. The pelvis is translated vertically so
the lowest vertices of both scaled foot meshes touch the ground plane (`y = 0`)
without changing joint angles. This uses the displayed foot geometry as an
approximation; it does not simulate soft tissue, contact forces, or footwear.
The foot markers remain at their anatomical offsets above the ground.

### ANSUR-resolved values

The `anthropometry` property exposes the resolved ANSUR reference, including
its `gender`, `percentile`, and `values`. The `values` mapping contains numeric
ANSUR columns in their original dataset units, predominantly millimetres,
with `stature_m` in metres. Its `height_m` and `height_cm` convenience
properties are derived from `stature_m`.

The `height_cm` property is in centimetres and `mass_kg` is in kilograms.
Anthropometric lengths and circumferences exposed by properties, markers, and
model spatial coordinates use OpenSim SI units (metres). Right- and
left-side measurements are independent: for example,
`set_left_arm_length()` changes the left side without scaling the right.
The read-only `crotch_height` property returns the ANSUR standing height from
the ground to the crotch, in metres, independent of the current posture.
`crouch_height` is an alias for the originally requested property name.

### Changing posture

`set_body_tilt(degrees)`, `set_body_roll(degrees)`, and
`set_body_yaw(degrees)` set the absolute ground-pelvis rotation coordinates
`pelvis_tilt`, `pelvis_list`, and `pelvis_rotation`; the corresponding
properties are `body_tilt`, `body_roll`, and `body_yaw`. These are OpenSim's
ordered z-x-y rotations, with positive angles following the right-hand rule,
not independent rotations about fixed world axes when combined. They rotate the
whole model about the pelvis origin without changing joint angles or
automatically regrounding the feet. Like other raw posture setters, they do
not enforce coordinate ranges; the bundled model's initial range is
approximately -90 to +90 degrees for each. Before exporting or reinitializing
with values outside that range, widen it as described below.

Direct setters for a single `User` joint coordinate also accept optional
`range_min` and `range_max` arguments, in degrees. A supplied bound replaces
the corresponding current bound; an omitted bound leaves it unchanged. When
either bound is supplied, the requested angle must be inside the resulting
range. For example:

```python
user.set_left_hip_flexionextension(110, range_min=-30, range_max=120)
```

The corresponding `<joint_property>_range` properties return the current
`(minimum, maximum)` coordinate limits in degrees. For example,
`user.left_knee_flexionextension_range` returns the current limits for the
left knee; the values update when a setter changes those limits. The same
pattern is available for the named posture properties, including the neck,
shoulder girdle, and articulated fingers.
For example, `right_shoulder_protraction_range` reports the OpenSim coordinate
limits; the separately named `right_scapular_protraction_range` remains the
collision-free admissible interval used by the scapular-protraction API.

Changing the range does not change the model's default coordinate values. If a
new range excludes a default, call `user.reinitialize()` after setting a valid
current angle and before initializing, exporting, or merging the model.
Coupled setters that solve a valid pose, such as the shoulder-girdle methods
below, retain their own admissible ranges.

For trunk torsion with the pelvis held at its current pose, use
`user.set_trunk_rotation(degrees)` (or `user.set_lumbar_rotation(degrees)`).
This changes only the lumbar rotation coordinate; positive turns the trunk
right and negative left. By contrast, `set_body_yaw` rotates the whole body
through the pelvis.

The shoulder-girdle convenience setters take angles in degrees:
`user.set_left_shoulder_elevation(degrees)`,
`user.set_right_shoulder_elevation(degrees)`,
`user.set_left_shoulder_protraction(degrees)`, and
`user.set_right_shoulder_protraction(degrees)`. Each preserves the other
sternoclavicular angle and uses the shoulder map to calculate the remaining
scapular coordinates, so the scapula follows the requested girdle position.
Each also accepts optional `range_min` and `range_max` bounds in degrees
after `degrees`; supplied bounds replace the corresponding current limits,
and the requested angle must lie within the resulting range.
Elevation here means raising/lowering the shoulder girdle, not raising the
humerus at the glenohumeral joint. Positive elevation raises and negative
depresses; positive protraction moves the shoulder forward and negative
retracts it. The model's coordinate ranges still apply.
The shoulder map is a saved bilinear model, fitted separately for M and F from
collision-free reference poses at the 10th, 50th, and 90th stature percentiles
and additional extreme statures (M: 150/205 cm; F: 140/195 cm). Each reference
minimizes the combined sum of distances from all scapular mesh vertices to the
arithmetic centroid of the rib-mesh vertices. At runtime the same coefficients
are used at every stature. If the predicted pose intersects that user's rib
mesh, the setter retains the predicted pose and emits a `RuntimeWarning` with
the largest detected mesh-contact count from the two collision-test input
orders (a mesh-resolution-dependent indicator, not penetration depth or
overlap volume). If predicted acromioclavicular coordinates exceed their
coordinate limits, they are clipped to those limits with a warning. The fitted
domain is protraction `[-10, 30]` degrees and elevation `[-10, 30]` degrees;
outside it, the predictor extrapolates with a warning.
Thus the high-ending request `(-20, -10)` still produces coordinates, but is
an extrapolation and may warn about collision.

The reference data, independent validation poses, and saved coefficients are
in `src/opensim_frameworks/models/user/assets/scapulothoracic_map_ground_truth.csv`,
`scapulothoracic_map_validation.csv`, and
`scapulothoracic_map_coefficients.csv`. Recreate them with
`python -m opensim_frameworks.models.user.generate_scapulothoracic_map`.
The validation table records signed coordinate errors, collision outcomes,
and objective regret at holdout angles; large angular errors can coexist with
small objective regret because the mesh-distance objective may have
near-equivalent scapular solutions. The reference poses are the best
collision-free candidates found by deterministic Sobol sampling and bounded
least-squares, not a mathematical certificate of global optimality.

On the 16 withheld angle pairs per gender, the M-map AC-angle MAE was
`[6.44, 2.48, 12.48]°` and its maximum absolute errors were
`[20.05, 6.55, 29.32]°` (protraction, upward rotation, axial rotation).
For F the corresponding values were MAE `[7.12, 3.19, 9.04]°` and maximum
absolute errors `[19.00, 6.74, 29.25]°`. No bilinear predictions intersected
the rib meshes at any of the five validation cohorts. Mean objective regret
was `0.13%` for M and `0.46%` for F (maximum `0.43%` and `1.02%`). Thus the fit
preserves the optimized mesh-distance objective well, but its coordinate
errors—especially axial rotation—are substantial and should not be interpreted
as precise anatomical angle predictions. Runtime checks still warn rather
than suppress predictions if an unvalidated or extrapolated pose intersects.
Across the combined 41 training and holdout angles at exact extreme statures,
the runtime produced outputs at every angle; collision warnings occurred in
3/41 poses for M150, 0/41 for M205, 5/41 for F140, and 5/41 for F195. The
detected contact-count proxy therefore remains useful for flagging the
height-dependent failures that the gender-specific regression cannot remove.

The cervical joints provide neck-base flexion/extension and lateral flexion
(`neck_base_flexion`, `neck_base_lateral_flexion`), and head flexion/extension,
lateral flexion, and rotation (`neck_flexion`, `neck_lateral_flexion`,
`neck_rotation`). The wrists support flexion/extension and radial/ulnar
deviation. `REYE`/`LEYE` mark the eye sockets, `RPALM`/`LPALM` mark the palm
centres, and foot markers identify the heel, toe, and fifth metatarsal; there
is no first-metatarsal marker in this model. Each foot has a subtalar degree
of freedom for inversion/eversion.

#### Articulated fingers

Each hand has independent proximal, middle and distal phalanges for the
index, middle, ring and little fingers. The thumb has a separate first
metacarpal and two phalanges. Its carpometacarpal joint provides opposition
and flexion; the other finger joints provide flexion and, at the four
metacarpophalangeal joints, abduction. Coordinates start **locked** at the
corrected reference pose. Unlock a coordinate before changing it:

```python
user.set_finger_coordinate_locked("right", "index", "mcp", "flexion", False)
user.set_finger_angle("right", "index", "mcp", "flexion", 20.0)
print(user.finger_angle("right", "index", "mcp", "flexion"))

# Equivalent joint-specific API, with an optional custom range in degrees:
user.set_right_index_mcp_flexion(20.0, range_min=0.0, range_max=45.0)
print(user.right_index_mcp_flexion)
```

Coordinates measure degrees relative to the corrected reference pose, which is
already flexed and is not an anatomical zero. Their bounds are approximate
and are checked by `set_finger_angle`. Every finger coordinate also has a
specific `set_<side>_<finger>_<joint>_<motion>` setter and matching
`<side>_<finger>_<joint>_<motion>` getter, such as
`set_right_index_mcp_flexion` and `right_index_mcp_flexion`. Use
`finger_coordinate` for direct OpenSim access. Finger bodies follow the
corresponding hand's scaling, including side-specific palm-length changes;
ANSUR does not provide individual finger lengths in this model.

The joint centres are geometric estimates: a sphere is fitted to the distal
20% of each parent long-bone mesh; the thumb carpometacarpal centre is based
on the closest trapezium and metacarpal vertices. Joint axes and rest-angle
estimates are approximate, and ranges are adapted from the
[AAH model](https://github.com/nishbo/ms_arm_and_hand), not validated for
these meshes. Each hand allocates 25% of its original mass to the moving
segments according to their bone bounding boxes, with cuboid inertias. This
preserves the original mass and first moment at the reference pose, but not
its full inertia tensor. These assumptions are for kinematics, not validated
finger dynamics.

The original pose contains intersections between some adjacent bones. Without
changing the mesh files, the model translates the child bone and its
descendants along an estimated distal direction at each listed joint:

| Digit | Proximal joint | Intermediate joint | Distal joint |
|---|---:|---:|---:|
| Index | 1.25 mm | 0 mm | 0 mm |
| Middle | 2.75 mm | 0 mm | 1 mm |
| Ring | 0 mm | 0.75 mm | 0.75 mm |
| Little | 2.5 mm | 0 mm | 0 mm |
| Thumb | 0 mm (CMC) | 1.25 mm (MCP) | 2.5 mm (IP) |

These are relative translations and therefore accumulate along a finger.
They were selected by checking the supplied bone meshes across sampled
joint poses, not measured on a subject. Tests check both sides, selected
anthropometries and representative flexion/abduction combinations; they do
not prove absence of self-intersection over every possible posture.

`user.hand_surface_intersections("right")` reports pairs of bone meshes
attached to different hand bodies whose triangle surfaces intersect or touch
in the current pose. It can identify a thumb crossing a palm bone or two
fingers crossing, but it does not prevent such poses. The check cannot
distinguish touching from penetration or detect complete containment without
surface intersection, and it does not check the motion between poses.

The meshes represent bones, not skin; some have open or non-manifold edges.
There are no finger muscles or general hand-object surface-contact model.
Neither moving the fingers nor a marker coincidence establishes a realistic
grip or guarantees absence of penetration.

The clavicles and the scapulae move with the shoulder girdle (`sc_*` and `ac_*`
coordinates), so their meshes are drawn on the bodies `clavicle_<side>` and
`scapula_<side>`. The bundled model has them in the same mesh as the thorax
(`hat_ribs_scap.vtp`); `models/user/girdle_meshes.py` splits it, keeping the
original, into `hat_ribs_torso.vtp`, `hat_clavicle_<side>.vtp` and
`hat_scapula_<side>.vtp` (run `python -m opensim_frameworks.models.user.girdle_meshes` or
`split_thorax_mesh(overwrite=True)`; the files are written in ASCII, as OpenSim
requires). With the girdle at zero the thorax and the
scapulae are exactly where they were before the split (checked on the vertices
at 175 and 205 cm); the clavicle mesh is only adapted visually (scaled along its
axis, about +19 % to +22 %, and moved so that its ends coincide with the
sternoclavicular and acromioclavicular centres); no kinematic quantity depends
on it.

The shoulder girdle can be driven by ONE angle, the protraction of the scapula
(`user.set_right_scapular_protraction(degrees)`, `user.right_scapular_protraction`
and the left-side equivalents; positive protracts, the shoulder goes forward,
negative retracts; degrees). The other four coordinates (`sc_elevation`,
`ac_protraction`, `ac_upward_rotation`, `ac_axial_rotation`) are computed so that
the scapula stays in contact with the rib cage (the `scapulothoracic_*`
residuals, kept as diagnostics), the height of the glenohumeral centre in the
torso frame is that of the rest pose (its lateral position is free), and, among
the solutions, the norm of the four coordinates from the rest pose is minimal.
The map is the nominal table of `scapular_protraction.NOMINAL_MAP` (values of the
biomechanics specialist: scapula at about 1 mm from the thorax mesh, height of the
glenohumeral centre as at rest, minimum norm; nearly independent of size), interpolated
with a monotone cubic. At the first use per user and side it is sampled every 2.5
degrees and each sample is checked with the exact collision of the scapula mesh against
the thorax and spine meshes (`opensim_frameworks.collision_detector`, both orders): the
samples that collide are excluded and `user.right_scapular_protraction_range`
(`left_...`) is the contiguous interval of valid values around the rest pose, -15 to
+25 degrees at 175 and 205 cm. A value outside it raises `ValueError` (no clamping).
`user.scapular_girdle_from_protraction("r", degrees)` returns the four dependent
coordinates for solvers. The cache is rebuilt when the user is rescaled. At
`sc_protraction = 0` the dependent coordinates are not exactly zero (up to 0.6 degrees):
the contact target is 1 mm, not the 0.3 mm of the rest pose.

`opensim_frameworks.extend_coordinate_range(model, name, minimum, maximum, units="degrees")`
(`utils/opensim.py`, for any `opensim.Model`) widens the range of a coordinate so that it
contains the given values; it never narrows a range and leaves the value, the default
and the `clamped` flag as they are (`User.extend_coordinate_range(name, minimum, maximum)`
is a thin adapter, in degrees for rotations). OpenSim does not clamp the state when a
value is set outside the range of a coordinate, but `initSystem()` refuses a default
value outside it, which makes `Framework.merge_to_model()` and the viewer fail for a
pose or a motion obtained without joint limits: widen the ranges, then re-initialise
(`model.initSystem()`, or `user.reinitialize()`, which copies the current values to the
defaults and gives the user a new state).

`to_osim()` exports the scaled model in its current pose. By default, it also
copies referenced meshes into a `Geometry` directory next to the `.osim` file.
`show()` opens the interactive viewer for the model.

#### Raw posture setters

Posture setters write the raw OpenSim coordinate value. Call
`update_state()` before reading values derived from the new posture, such as
joint centres, centre of mass, or muscle lengths and forces. Posture getters
read the coordinate directly and do not require `update_state()`; they return
the value actually held by OpenSim, including any coordinate clamping.

### Joint centres and derived measurements

Each joint has two properties. `<joint>` (for example `user.left_elbow`)
returns the live OpenSim joint, downcast to its concrete class (`PinJoint`,
`CustomJoint` or `UniversalJoint`), so its class-specific API is available.
`<joint>_center` (for example `user.left_elbow_center`) returns the current
child-frame origin in the ground frame as an `(x, y, z)` tuple, in metres.
Before this change `user.left_elbow` returned that tuple; code that needs the
coordinates must now use `left_elbow_center`.

```python
elbow = user.left_elbow            # opensim.PinJoint
x, y, z = user.left_elbow_center   # metres, ground frame
```

Derived geometric measurements are calculated from those
centres at the current posture and are not ANSUR measurements. For example,
`shoulder_width` is the distance between the shoulder joint centres, whereas
`biacromial_breadth` is an ANSUR measurement; they are independent and
generally do not have the same value.

`ankle_thickness` (metres) is an estimate of the antero-posterior ankle
thickness: the minor axis of the ellipse whose major axis is the ANSUR
`bimalleolarbreadth` and whose perimeter equals the ANSUR `anklecircumference`.
It does not depend on posture.

### Known update_state() limitation

The patella coordinates (`knee_angle_l_beta` and `knee_angle_r_beta`) are
coupled to the corresponding knee coordinates by
`CoordinateCouplerConstraint`. After changing a knee angle, a plain
`update_state()` does not resolve that coupling. Use OpenSim assembly to
enforce the constraint before relying on the resulting patella joint-centre
positions.

## Bike and fitting

The bike's world frame uses `x` forward, `y` upward, and `z` to the right.
Lengths and positions in the public `Bike` API are in **millimetres**, angles
in **degrees**, forces in newtons, and densities in kg/m³; OpenSim calculations
remain in SI units. The frame, saddle, mounts, and handlebar are fixed; the
crankset and pedals rotate.

`Bike(...)` configures the seat-tube, handlebar-tube, and slide ranges and
steps; crank-axis position and crank length; pedal and handlebar dimensions;
component densities; and braking force. For example, `seat_tube_steps=20`
defines 21 positions (indices 0–20), while `seat_tube_step` selects one
position. If omitted, the middle index is selected.

To run the fitting procedure:

```python
from opensim_frameworks import Bike, User

bike = Bike()
user = User("M", height_cm=178.0, mass_kg=75.0)
framework = bike.fit_user(
    user,
    shoe_height_mm=30.0,
    trunk_angle_deg=45.0,
    shoulder_flexion_deg=75.0,
    elbow_flexion_deg=15.0,
)
```

`fit_user()` modifies the bike and user, then returns a `Framework` containing
both models and the feet coupled to the pedals. Default posture targets are a
45° trunk angle, 75° shoulder flexion, and 15° elbow flexion. The default user
is the male reference at 170 cm and 70 kg. During inverse kinematics, shoulder
and elbow flexion are shared bilaterally, while shoulder adduction remains
independent on each side. The final fit is available in `bike.fit_report`. If
the selected geometry cannot satisfy both the target height and hand position,
fitting retains the best result and emits a `UserWarning` describing the
residuals.

Tube angles are derived from the start and end points of their ranges rather
than specified directly. `seat_tube_range_mm` and
`handlebar_tube_range_mm` each use `((x0, y0), (x1, y1))` in global
coordinates (millimetres, with z always zero); `seat_tube_steps` and
`handlebar_tube_steps` specify the number of intervals. Seat and handlebar
slides are relative to the top of their tube: `seat_slide_range_mm` and
`handlebar_slide_range_mm` are one-dimensional `(start, end)` ranges in
millimetres, with `*_slide_steps` and `*_slide_angle_deg` defining their
positions and direction in the XY plane. `seat_tube_angle_deg` and
`handlebar_tube_angle_deg` are read-only properties derived from these points.
`frame_tube_diameter_mm` defines the frame-tube diameter.

Directed angles in the XY plane are measured from +X toward +Y by the
right-hand rule (positive rotation about +Z). A seat tube that rises backward
has an angle greater than 90° (about 104° by default). The top of the screen
tilts according to `screen_inclination_deg` (40° by default).
`horn_pitch_deg` raises the horns when positive; positive `horn_roll_deg`
rotates them medially, toward the bike's centre plane. The two horns are
oriented independently; the handlebar has no global tilt. The default
`crank_axis_position_mm` is `(0, 322, 0)`.

Fitting centres the midpoint between the `TOE` and `MT5` markers on the pedal
and sets its distance from the pedal surface, measured along the surface
normal, to `shoe_height_mm`. In pedal-local coordinates, the midpoint is
centred along the surface, and its distance from the pedal axle is half the
pedal thickness plus `shoe_height_mm`. The feet are rigidly coupled to their
pedals, so this distance is maintained as the crank and pedals rotate. The
right foot and pedal remain horizontal; the left pedal follows the foot
inclination while the left ankle remains neutral. Inverse kinematics also
minimizes the alignment error between the sole plane and pedal top, and
between the longitudinal axes of the foot and pedal. Subtalar rotation can
correct sole inclination, but orientation targets remain subordinate to
placing the markers on the pedal. The fit and residuals are available in
`bike.fit_report`.

With `allow_ik_adjustment=False`, the requested trunk, shoulder, and elbow
angles remain fixed while the fitting procedure can adjust other degrees of
freedom. Setting `trunk_angle_deg=None` uses the initial lumbar posture as a
reference but allows inverse kinematics to adjust it to reach the handlebar
horns. In this mode, the handlebar height is selected to approach the saddle
height.

## Visual ergonomics

`VisualErgonomicsFramework`, exported from `opensim_frameworks.framework`,
extends `Framework` with a rectangular visual cone anchored at the midpoint
between the eyes and surfaces representing hand reachability. Each hand is
articulated relative to the radius by a joint supporting wrist flexion/
extension and radial/ulnar deviation. The `RPALM` and `LPALM` markers are
attached to the hand bodies, identify the palm centres, and are positioned
using anthropometric palm length. The cone opens forward; its upper edge is
parallel to the head plane through the eyes and its vertical extent points
downward. The line of sight has a separate orientation. Overlays are included
in the framework and appear in the viewer.

```python
from opensim_frameworks import Bike, User
from opensim_frameworks.framework import VisualErgonomicsFramework

user = User("M", height_cm=178.0, mass_kg=75.0)
bike = Bike()
bike.fit_user(user)
ergonomics = VisualErgonomicsFramework(
    user,
    bike,
    line_of_sight_offset_deg=-15.0,
)

posture_optimized = ergonomics.optimize_user_position(
    neck_base_flexion_deg=(-30.0, 30.0),
    lumbar_framework_deg=0.0,
    right_shoulder_flexion_deg=(20.0, 90.0),
)
optimized = posture_optimized.optimize_screen_position(
    screen_horizontal_offset_mm=(150.0, 250.0),
    screen_vertical_offset_mm=(32.0, 100.0),
    screen_incline_range_deg=(10.0, 90.0),
)
view_state = optimized.get_view_state()
```

`line_of_sight_offset_deg` sets the line-of-sight angle relative to the head
plane through the eyes; the default `-15°` points downward. It is independent
of the cone's size: the upper edge always coincides with the head plane, while
`cone_height_angle_deg` sets the downward extent. `optimize_screen_position`
does not change the `User` posture. It makes the screen perpendicular to the
current line of sight and moves it along that line to the nearest position
satisfying reachability and equipment-position constraints. If the requested
inclination is outside the supplied range, the nearest allowed inclination is
used and a `UserWarning` is emitted before positioning continues. A
`ValueError` may still be raised if the line of sight cannot be represented by
the screen model or if no position satisfies the other constraints.

`optimize_user_position` runs sequential stages to maximize reachability,
restore the palm positions, and align the line of sight with the screen
centre. If arm or neck ranges prevent exact restoration or alignment, the
closest allowed posture is retained and a `UserWarning` is emitted instead of
aborting. Palm positioning uses bounded least squares; gaze optimization
selects the neck coordinates with the most independent effects and optimizes
them within their bounds.

For screen parameters, a number fixes an offset or inclination, while a
two-number tuple defines a range. Unspecified offsets remain free within the
equipment constraints; inclination is determined by perpendicularity to the
line of sight. With `inplace=False`, the method returns an independent
framework; with `inplace=True`, it updates only the current framework's screen
and returns `None`. For `User` coordinates, `None` preserves the current value,
a number fixes it, and a two-number tuple defines an optimization range.
`optimize_user_position` exposes neck, arm, elbow, forearm, wrist, and lumbar
flexion coordinates while keeping the screen fixed. By default, neck-base
flexion and head flexion are optimized from -45° to 45°, and head rotation
from -30° to 30°. If a value or range exceeds a parameter's current limits,
the limits are expanded and a warning is emitted. If joint ranges prevent the
palm-restoration or gaze-alignment target, the admissible solution with the
smallest residual is kept and a warning is emitted; the resulting values
remain within the requested ranges. Invalid inputs and the absence of a screen
position satisfying geometric constraints still raise `ValueError`.

During `optimize_user_position`, the trunk flexes until the entire screen is
inside at least one reachability sphere or the permitted limit is reached.
Each sphere is centred at a shoulder joint, with a radius equal to the
maximum shoulder-to-palm distance sampled with the elbow fully extended.
Next, shoulder, elbow, forearm, and wrist flexion return the palms to their
initial positions; when bounds prevent this, the in-range posture with the
smallest residual is kept. Finally, neck coordinates are adjusted with
bounded least squares to align the line of sight with the screen centre. The
two most independent coordinates are selected and the others remain
unchanged. Metrics are calculated for the final posture. Screen-contact
reachability extends the palm-centre reach by the distance to the hand's
distal endpoint; the lumbar stage continues to use the shoulder-to-palm
radius.

The shoulder-to-palm reach radius is estimated with the elbow extended,
sampling shoulder flexion from 0° to 180° and adduction/abduction from -30° to
30°. Forearm and wrist remain within the ranges defined by the model.

By default, the line of sight is angled 15° downward from the head plane
through the eyes. The cone spans 30° vertically, from 0° to 30° below the eye
plane, independently of the line-of-sight offset. Its horizontal span is 30°
total (15° on each side). Turville et al. (1998) and Burgess-Limerick et al.
(2000) support placing displays below eye level and report postural trade-offs
at greater inclinations. The sources do not define an equivalent numerical
horizontal limit; the 30° total width is a conservative symmetric
approximation in this model, not a universal ergonomic threshold.

References: Turville et al., *Applied Ergonomics*, 29(4), 239–246 (1998),
DOI: 10.1016/S0003-6870(97)00048-3
([PubMed/NLM](https://pubmed.ncbi.nlm.nih.gov/9701537/));
Burgess-Limerick et al., *Human Factors*, 42(1), 140–150 (2000),
DOI: 10.1518/001872000779656598
([PubMed/NLM](https://pubmed.ncbi.nlm.nih.gov/10917150/)); Canadian Centre
for Occupational Health and Safety, [Monitor Positioning](https://www.ccohs.ca/oshanswers/ergonomics/office/monitor_positioning.html).

`get_view_state()` returns the incidence angle (0° is perpendicular to the
screen) and the percentages of the screen visible in the cone and reachable
by the hands. Percentages are estimated on a regular grid. It also reports
`trunk_angle_from_horizontal_deg`, `right_shoulder_flexion_deg`,
`left_shoulder_flexion_deg`, `right_elbow_flexion_deg`,
`left_elbow_flexion_deg`, `neck_base_flexion_deg`, and
`head_flexion_deg`, all in degrees. Trunk angle is measured from the
horizontal (90° when upright); `neck_base_flexion_deg` is neck flexion
relative to the trunk, and `head_flexion_deg` is head flexion relative to the
neck base. Reachability compares screen points against shoulder-centred
reach spheres extended from the palm centre to the hand's distal endpoint
using `handlength` and `palmlength`. The viewer displays only a spherical
surface oriented from the shoulder toward the screen centre, with a 45°
half-angle; this is a visual limitation and does not apply to the metric.

Additional arm and neck coordinates can be bounded through the explicit
`optimize_user_position` arguments, for example
`right_shoulder_flexion_deg=(60.0, 90.0)` and
`right_elbow_flexion_deg=(10.0, 35.0)`. These limits affect the optimized
posture used to maintain the grip. Reachability radius is instead calculated
with the arms extended, while trunk and pelvis remain in their current
posture. Screen offsets are bounded with
`screen_horizontal_offset_range_mm` and `screen_vertical_offset_range_mm`.
The constraint is checked over the entire screen surface: the screen cannot
move closer to the rider than the handlebar centre or lower than the
handlebar.

Other bike parameters and properties:

- `crank_spacing_mm` is the distance between the crank centre planes.
- `pedal_spacing_mm` is the distance between the pedals' inner faces. Its
  default is 185 mm and it is independent of `crank_spacing_mm`.
- `screen_width_mm`, `screen_height_mm`, and `screen_inclination_deg` define
  the screen dimensions and inclination.
- `screen_vertical_offset_mm` and `screen_horizontal_offset_mm` position the
  screen base relative to the handlebar centre. They must be positive and move
  the screen upward and forward.
- `screen_base` and `screen_center` return world coordinates for the screen
  base and centre in millimetres. The screen and its support are connected.
- The saddle uses rounded ellipsoidal meshes: its rear is wide and its front
  tip tapers. `seat_length_mm`, `seat_width_mm`, and `seat_height_mm` control
  its dimensions.

## STEP import

STEP import is available from `opensim_frameworks.models.equipment`. The
parser creates OpenSim bodies with mass, centre of mass, and inertia derived
from geometry and STEP material densities; surface colours are preserved in
VTP meshes. Nodes can be nested dictionaries representing assemblies. Mesh
leaves are a `Path`, or a tuple of `Path` objects when colour preservation
requires multiple files.

```python
from opensim_frameworks.models.equipment import read_step, weld_bodies

body_tree, mesh_tree = read_step(
    "cad/frame.step",
    "output/meshes",
    density_kg_m3=7850.0,
)
```

`weld_bodies(bodies, meshes=None)` combines the mass, centre of mass, and
inertia of bodies expressed in the same reference frame. If `meshes` is
provided, it must contain one path (or a list/tuple of paths) per body in the
same order. Meshes are fused by colour, opacity, and representation; scales
are applied to the resulting VTP files, which are written next to the source
meshes. The function returns only the `Body` when `meshes` is `None`;
otherwise it returns `(Body, Path | list[Path])`. Source objects are not
modified. In `HighRowPlateloaded`, components that must move independently
remain separate bodies connected by `WeldJoint`.

```python
combined_body, fused_meshes = weld_bodies(
    [body_a, body_b],
    ["meshes/a.vtp", ("meshes/b1.vtp", "meshes/b2.vtp")],
)
```

STEP-tree utilities weld a complete tree or extract one component with its
descendants:

```python
from opensim_frameworks.models.equipment import (
    extract_step_body_and_mesh,
    read_step,
    weld_step_body_mesh_tree,
)

body_tree, mesh_tree = read_step(
    "cad/frame.step",
    "output/meshes",
    density_kg_m3=7850.0,
)
part_body, part_meshes = extract_step_body_and_mesh(
    body_tree,
    mesh_tree,
    "part_name",
    remove=False,
)
frame_body, frame_meshes = weld_step_body_mesh_tree(body_tree, mesh_tree)
```

`extract_step_body_and_mesh()` removes the extracted node from both trees by
default and prunes empty ancestor assemblies; set `remove=False` to preserve
the input trees. `read_vtp_vertices()` reads vertex coordinates from one or
more VTP files. `body_mass_center_array()` converts an OpenSim body's centre
of mass to a NumPy array, while `get_referenced_meshes()` returns the meshes
attached to a model and their referenced file names. These utilities are
also available from the top-level `opensim_frameworks` namespace.

`vec3_to_numpy()` and `numpy_to_vec3()` convert between an OpenSim `Vec3`
and three finite numeric coordinates. The former returns an independent
NumPy array with shape `(3,)`; the latter also accepts a list or tuple.
These conversions preserve the coordinates' units and reference frame:

```python
import opensim_frameworks as osf

coordinates = osf.vec3_to_numpy(body.getMassCenter())
vector = osf.numpy_to_vec3(coordinates)
```

`rotation_to_numpy()` and `numpy_to_rotation()` convert between an OpenSim
`Rotation` and a NumPy matrix with shape `(3, 3)`. They preserve row and
column order without changing reference frames. Both validate that the
matrix is finite and represents a proper rotation (orthonormal with
determinant +1, within an absolute tolerance of `1e-6`). The conversion
does not silently orthogonalize the input:

```python
rotation_matrix = osf.rotation_to_numpy(body.getTransformInGround(state).R())
rotation = osf.numpy_to_rotation(rotation_matrix)
```

`get_mesh_vertices_in_ground()` and `get_mesh_vertices_local()` return scaled
mesh vertices in Ground or in the named body's local frame. For selecting a
support surface, `get_mesh_surface_in_ground()` and
`get_mesh_surface_local()` return its area-weighted center, unit normal, and
triangle vertices in the corresponding frame. Supply `expected_normal` in that
same frame; `get_mesh_surface_local()` accepts an `opensim.Model`, including
the `opensim_frameworks.Model` subclass.

`translate_model(model, state, vector, inplace=False)` and
`rotate_model(model, state, origin, angles, degrees=True, inplace=False)`
apply rigid transformations in Ground. Translation vectors and rotation
origins are in metres; rotations use successive mobile X, Y, and Z axes and
are in degrees by default. Both functions return a copy as an
`opensim_frameworks.Model` by default, or modify and return the input model
when `inplace=True`. For in-place transformations, the model is reinitialized,
so use its new state rather than the state passed to the function.

## Composition with `Framework`

`Framework` is a dictionary-like container of separate OpenSim models
associated with names. Members can be accessed with either
`framework["user"]` or, when the name is not reserved, `framework.user`.

```python
from opensim_frameworks import Bike

framework = Bike().fit_user()
state = framework.initSystem()
composite = framework.composite
standalone_model = framework.merge_to_model()
```

`initSystem()` rebuilds and initializes a composite snapshot; models stored
in the framework remain separate. Direct changes to a member, for example
`framework["user"].set_neck_flexion(30)`, update that model. A subsequent
`merge_to_model()` reads the current member states and creates a new,
independent `opensim.Model`. An already initialized composite snapshot is not
updated automatically; call `initSystem()` again to rebuild it. `forward()`
and `settle_under_gravity()` synchronize results back to member models. After
manually changing the composite state, call `update_state()` to transfer
coordinates and speeds. The `only`, `exclude`, and `include_couplings`
parameters of `merge_to_model()` select which members and couplings to
include.

Framework couplings are recreated in composite snapshots and do not directly
modify member models. The main operations are:

- `couple_weld()` to weld two frames;
- `couple_point()` to make two frame points coincide;
- `couple_coordinate()` to drive a coordinate from other coordinates;
- `couple_joint()` to connect a joint in an otherwise ground-rooted model to
  a frame;
- `add_force()`, `add_constraint()`, and `add_controller()` to add OpenSim
  components to the composite;
- `uncouple()` to remove a coupling.

Component references are `(model_name, OpenSim_path)` tuples, for example
`("user", "/bodyset/hand_r")`. All models in a framework must use consistent
gravity. `set_gravity((0.0, -9.81, 0.0))` sets a common gravity vector in m/s².

`forward(final_time)` integrates to the specified absolute time in seconds.
`settle_under_gravity(duration_s)` integrates for the specified duration from
the current time but does not check whether the system has reached
equilibrium. Integration through `opensim.Manager` explicitly rejects models
containing an `opensim.FreeJoint`.

## Physical tools

`Tool` is the base abstraction for physical components that add bodies and
joints to an OpenSim model. `Pulley` adds a rotating disk and cylindrical cable
wrap surface; `Cable` adds a massless elastic `opensim.PathSpring` between two
frame-fixed points, optionally routed over an ordered sequence of pulleys.
These objects are added directly to an `opensim.Model`, independently of
`Framework`.

```python
import opensim
from opensim_frameworks import Cable, Pulley

model = opensim.Model()
pulley = Pulley(
    radius_m=0.05,
    width_m=0.02,
    cable_in_deg=135.0,
    cable_out_deg=45.0,
    name="pulley",
)
pulley.add_to_model(model)

cable = Cable(
    name="cable",
    start_frame=model.getGround(),
    start_point_m=(-0.2, 0.03, 0.0),
    end_frame=model.getGround(),
    end_point_m=(0.2, 0.03, 0.0),
    pulleys=(pulley,),
)
cable.add_to_model(model)

state = model.initSystem()
length_m = cable.get_length(state)
tension_n = cable.get_tension(state)
entry_point_m, exit_point_m = cable.get_pulley_contact_points(pulley, state)
```

Add each pulley to the model before adding a cable that uses it. Cable endpoints
are specified in their respective `PhysicalFrame` coordinates; dimensions and
positions use metres, stiffness uses N/m, and cable contact angles use degrees.
Pulley orientation uses radians. If `resting_length_m` is omitted, the cable
uses the routed path length in the model's initial configuration, avoiding
initial preload. The cable slides frictionlessly over pulleys: pulley rotation
does not impose a no-slip constraint on the cable. `get_length()` reports the
current routed length, `get_tension()` its current force, and
`get_pulley_contact_points()` the entry and exit points in Ground coordinates.

`Pulley` and `Cable` expose property setters and matching `set_*` methods for
their constructor settings, such as `pulley.set_radius_m(...)` and
`cable.set_stiffness_n_m(...)`. Their `clone()` and `copy()` methods return
detached configurations; a Cable copy reuses its endpoint frames and pulley
tools, so those components must belong to the target model before it is added.
Rename a copied component before adding it when its original name is already
in use.

An `Equipment` can own multiple cables. `equipment.add_cables(cable)` accepts a
single cable or an iterable, and `equipment.cables` returns the attached cables
as a tuple. `equipment.remove_cable(cable)` removes a cable by object or name
and reinitializes the model. `Equipment.copy()` and `Equipment.clone()` keep
the cable wrappers bound to the corresponding components in the copied model.

## Visualization and export

```python
from opensim_frameworks import FrameworkViewer

viewer = FrameworkViewer(framework, sampling_frequency_hz=30.0)
window = viewer.show(loop=True)
viewer.save_snapshot(
    path="output/pose.svg",
    time_s=1.5,
    camera_position=(2.0, 1.5, 0.0),
    camera_focal_point=(0.0, 1.0, 0.0),
    camera_view_up=(0.0, 1.0, 0.0),
    show_ground=False,
    show_axes=True,
    show_muscles=False,
    show_markers=True,
    show_reachability=False,
    show_vision_cone=True,
)
viewer.save_animation(
    "output/motion.mp4",
    camera_position=(2.0, 1.5, 0.0),
    camera_focal_point=(0.0, 1.0, 0.0),
    camera_view_up=(0.0, 1.0, 0.0),
    show_ground=False,
    show_axes=True,
    show_muscles=False,
    show_markers=True,
    show_reachability=False,
    show_vision_cone=True,
)
```

`FrameworkViewer` accepts a `Framework`, `Model`, or
`opensim.Model`; internally it always works with a `Framework`. A plain
OpenSim model can be accompanied by an `opensim.StatesTrajectory`. `show()`
opens the interactive viewer and returns a playback-control window. A
framework with recorded states is interpolated at
`sampling_frequency_hz`; a static framework has playback disabled. The
window provides playback, stop, seek, and repeat controls; preset camera
views; and visibility toggles for ground, muscles, markers, XYZ axes, the
visual cone, and reachability regions.

`save_snapshot(path=...)` exports an **SVG** or **PNG** image without opening
a window, based on the destination extension. For PNG output, `dpi` sets the
DPI recorded in the metadata (300 by default) and `size` configures pixel
dimensions. Select a frame with `frame` or a time with `time_s`; times must
match a recorded state or a sample at `sampling_frequency_hz`, and are
interpolated with a cubic spline. If neither is supplied, the first available
state is used. Export does not modify the source models.

`camera_position`, `camera_focal_point`, and `camera_view_up` configure the
camera and focal point in world coordinates (metres). If omitted, the camera
is fitted automatically. The Boolean options `show_ground`, `show_axes`,
`show_muscles`, `show_markers`, `show_reachability`, and `show_vision_cone`
control the ground grid, XYZ axes, muscle paths, markers, and overlays; they
are all enabled by default. Other image extensions are not supported.

`save_animation(path=...)` exports the framework's recorded trajectory as an
off-screen **MP4** at the viewer's sampling frequency. At least two recorded
states are required. It accepts the same camera and visibility options as
`save_snapshot()`; `size` must contain positive even frame dimensions. The
sampling frequency is configurable through the viewer's
`sampling_frequency_hz` property. `save_player(path=...)` builds a
self-contained Windows player and retains the `clean` option for rebuilding
its cached runtime. `save_framework(path=...)` writes an `.osf` archive with
member models, configurations, couplings, trajectories, and geometry assets.
For framework-level serialization, use `framework.to_osf(path)` and
`Framework.from_osf(path)`. Import modules that define custom `Model`
subclasses before loading an archive so their classes are registered. For
example:

```python
from opensim_frameworks import Framework

# `framework` is the Framework instance to save.
framework.to_osf("framework.osf")
restored = Framework.from_osf("framework.osf")
```

`FrameworkViewer.save_framework(path)` delegates to `framework.to_osf(path)`.
All save methods accept `overwrite=True` by default. `User.show()` and
`Framework.show()` also provide a shortcut to open the viewer.

`equipment.show_motion(duration=5.0, fps=30.0)` opens a looping viewer and
waits until it closes. It sweeps every independently movable coordinate
through its finite range and back, and samples dependent coordinates from
the model constraints. The animation uses a copy, so the equipment's state
and coordinate locks are unchanged; prescribed motions are disabled only
on the copy so their coordinates can also be swept.

## Tests

The repository configures pytest through `pyproject.toml`; tests are grouped
by package area (`framework`, `models`, `viewer`, and `package`). After
installing the test extra, run:

```powershell
python -m pytest
```

In VS Code, select the interpreter containing OpenSim and configure pytest as
the Python test framework.

## Public API

The top-level `opensim_frameworks` namespace exposes `User`, `Bike`,
`IRON_DENSITY_KG_M3`, `Framework`, `FrameworkViewer`,
`Tool`, `Pulley`, `Cable`, `DEFAULT_CABLE_STIFFNESS_N_M`, `VTKVisualizer`,
`MotionData`, `MotionPlayer`, `PlayerWindow`, `DEFAULT_SIZE`, and `VIEW_NAMES`.

`Equipment`, `Screen`, `read_step`, `weld_bodies`,
`extract_step_body_and_mesh`, and `weld_step_body_mesh_tree` are available
from `opensim_frameworks.models.equipment`. `read_vtp_vertices`,
`body_mass_center_array`, `get_mesh_vertices_in_ground`,
`get_mesh_vertices_local`, `get_mesh_surface_in_ground`, `get_referenced_meshes`,
`vec3_to_numpy`,
`numpy_to_vec3`, `rotation_to_numpy`, `numpy_to_rotation`, `translate_model`,
and `rotate_model` are also exposed from the top-level namespace. Translation
no longer takes coordinate-axis mappings: it moves all Ground-attached model
components rigidly along the supplied Ground vector.
`VisualErgonomicsFramework` is available from
`opensim_frameworks.framework`. Geometric primitives and OpenSim body
builders are exposed from `opensim_frameworks.bodies`, including `Box`,
`Cylinder`, `Disk`, `Ellipsoid`, `Sphere`, `Tube`, and `mass_properties`.
`weld_bodies` combines rigidly connected OpenSim bodies. Primitives use SI
units, and their builders provide helpers for calculating mass properties
and adding welded or articulated bodies to OpenSim models.
