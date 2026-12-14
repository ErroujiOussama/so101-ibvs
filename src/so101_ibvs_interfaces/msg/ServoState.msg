# One control step. Everything needed to reproduce the plots.
std_msgs/Header header      # stamp of the image that produced this step
string method               # controller variant, e.g. "mean+robust"
bool active                 # false while the controller only monitors the error
bool valid
bool converged
string reason               # why valid is false
float32 rms_error_px        # weighted RMS feature error
float32 gain
float32 condition           # condition number of the weighted task Jacobian
float64[6] camera_twist     # commanded (v, w) in the camera optical frame
float64[6] target_twist     # estimated apparent target motion
float64[] joint_position    # measured, interpolated at the image stamp
float64[] joint_velocity    # commanded
int32[] ref_id
float32[] weight            # robust weight per feature in [0, 1]
float32[] depth             # estimated depth per feature [m]
