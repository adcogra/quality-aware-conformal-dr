Table skeleton (test)

| Regime | All | Good | Usable | Reject | Usable+Reject |
| --- | --- | --- | --- | --- | --- |
| a | 0.949 [0.942, 0.955] (n=12142) | 0.952 [0.942, 0.962] (n=4918) | 0.954 [0.941, 0.967] (n=1893) | 0.917 [0.899, 0.932] (n=1645) | 0.938 [0.927, 0.949] (n=3538) |
| b | 0.951 [0.945, 0.957] (n=12142) | 0.956 [0.946, 0.965] (n=4918) | 0.956 [0.943, 0.968] (n=1893) | 0.918 [0.900, 0.933] (n=1645) | 0.940 [0.929, 0.950] (n=3538) |
| c | 0.949 [0.943, 0.955] (n=12142) | 0.953 [0.943, 0.963] (n=4918) | 0.952 [0.937, 0.965] (n=1893) | 0.917 [0.899, 0.933] (n=1645) | 0.937 [0.925, 0.948] (n=3538) |

| Regime | LAC grouping | Coverage Good | Coverage Usable | Coverage Reject | Reject class 1 | Missed referables in Reject |
| --- | --- | --- | --- | --- | --- | --- |
| a | marginal | 0.918 | 0.915 | 0.843 | 0.642 | 0.224 |
| a | marginal_x_class | 0.928 | 0.903 | 0.818 | 0.923 | 0.077 |
| a | mondrian_eyeq | 0.902 | 0.918 | 0.898 | 0.725 | 0.275 |
| a | mondrian_eyeq_x_class | 0.903 | 0.910 | 0.894 | 0.905 | 0.095 |
| a | mondrian_pred | 0.905 | 0.913 | 0.895 | 0.721 | 0.275 |
| a | mondrian_pred_x_class | 0.904 | 0.900 | 0.881 | 0.903 | 0.097 |
| b | marginal | 0.915 | 0.913 | 0.835 | 0.659 | 0.200 |
| b | marginal_x_class | 0.926 | 0.907 | 0.818 | 0.923 | 0.077 |
| b | mondrian_eyeq | 0.901 | 0.917 | 0.904 | 0.754 | 0.246 |
| b | mondrian_eyeq_x_class | 0.903 | 0.904 | 0.897 | 0.921 | 0.079 |
| b | mondrian_pred | 0.903 | 0.913 | 0.895 | 0.736 | 0.259 |
| b | mondrian_pred_x_class | 0.906 | 0.901 | 0.888 | 0.905 | 0.092 |
| c | marginal | 0.918 | 0.912 | 0.840 | 0.622 | 0.242 |
| c | marginal_x_class | 0.928 | 0.901 | 0.819 | 0.916 | 0.084 |
| c | mondrian_eyeq | 0.903 | 0.918 | 0.902 | 0.732 | 0.268 |
| c | mondrian_eyeq_x_class | 0.906 | 0.905 | 0.894 | 0.903 | 0.097 |
| c | mondrian_pred | 0.905 | 0.907 | 0.898 | 0.723 | 0.270 |
| c | mondrian_pred_x_class | 0.909 | 0.894 | 0.882 | 0.897 | 0.103 |

| Family | Step | Criterion | 95% CI | Met | Confirmatory | Accepted |
| --- | --- | --- | --- | --- | --- | --- |
| H1 (fixed sequence) | b-a Usable+Reject (gain) | lower_gt 0.0 | [-0.0026, 0.0061] | False | True | False |
| H1 (fixed sequence) | b-a Good (non-inferiority) | lower_gt -0.01 | [0.0005, 0.0068] | True | False | False |
| H1 (fixed sequence) | c-a Usable+Reject (gain) | lower_gt 0.0 | [-0.0064, 0.0033] | False | False | False |
| H1 (fixed sequence) | c-a Good (non-inferiority) | lower_gt -0.01 | [-0.0029, 0.0051] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8238, 0.8616] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8827, 0.9134] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8796, 0.9103] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8877, 0.9159] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.9013, 0.9281] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8837, 0.9127] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8153, 0.8654] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8790, 0.9258] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8729, 0.9200] | True | True | True |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8933, 0.9206] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8762, 0.9247] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime a, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8784, 0.9205] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8157, 0.8526] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8880, 0.9184] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8785, 0.9099] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8847, 0.9142] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8875, 0.9169] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8866, 0.9156] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8054, 0.8561] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8717, 0.9294] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8655, 0.9198] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3a marginal | upper_lt 0.9 | [0.8907, 0.9188] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8726, 0.9238] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime b, secondary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8766, 0.9199] | True | False | False |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8204, 0.8579] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8854, 0.9173] | True | True | True |
| H3 LAC, primary (conditional on calib_C; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8816, 0.9137] | True | True | True |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8901, 0.9190] | False | True | False |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8921, 0.9205] | True | False | False |
| H3 APS, secondary (conditional on calib_C; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8869, 0.9161] | True | False | False |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8159, 0.8629] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8722, 0.9324] | True | True | True |
| H3 LAC, primary (calib_C resampled, secondary; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8654, 0.9245] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3a marginal | upper_lt 0.9 | [0.8916, 0.9201] | False | True | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3b mondrian_eyeq | lower_ge 0.87 | [0.8737, 0.9238] | True | False | False |
| H3 APS, secondary (calib_C resampled, secondary; regime c, primary regime) | H3c mondrian_pred | lower_ge 0.87 | [0.8768, 0.9193] | True | False | False |
| H2 (regime a, secondary regime) | real (EyeQ) | lower_gt 0.0 | [0.3028, 0.3450] | True |  | True |
| H2 (regime a, secondary regime) | synthetic (level) | lower_gt 0.0 | [0.3790, 0.4053] | True |  | True |
| H2 (regime a, secondary regime) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.0756, -0.0585] | False |  | False |
| H2 (regime b, secondary regime) | real (EyeQ) | lower_gt 0.0 | [0.3204, 0.3613] | True |  | True |
| H2 (regime b, secondary regime) | synthetic (level) | lower_gt 0.0 | [0.2916, 0.3228] | True |  | True |
| H2 (regime b, secondary regime) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.0600, -0.0399] | False |  | False |
| H2 (regime c, primary) | real (EyeQ) | lower_gt 0.0 | [0.1508, 0.1951] | True |  | True |
| H2 (regime c, primary) | synthetic (level) | lower_gt 0.0 | [0.1712, 0.1999] | True |  | True |
| H2 (regime c, primary) | epistemic minus aleatoric (EyeQ) | lower_gt 0.0 | [-0.2036, -0.1725] | False |  | False |
