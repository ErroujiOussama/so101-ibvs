# Correspondences between the reference image and one live frame.
std_msgs/Header header      # stamp of the live image
string frontend             # e.g. "aliked_lightglue"
uint32 n_reference          # keypoints in the reference image
uint32 n_raw                # matches before geometric verification
float32 latency_ms          # detection + matching wall time
int32[] ref_id              # index of the matched reference keypoint, constant over time
float32[] u                 # live pixel coordinates
float32[] v
float32[] u_ref             # reference pixel coordinates
float32[] v_ref
float32[] score             # matcher confidence in [0, 1]
