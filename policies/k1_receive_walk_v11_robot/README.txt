Receive v11 (2026-12-08): v10 model_20799 trained 1500 more iterations under the same robot conditions (PAM v5,
MJLAB_K1_MOTOR=sysid; scripts/dribbling/run_receive_v11_robot.sh). It plateaued: no checkpoint is clearly better
than v10. 8192 robots each (test_k1_receive_big.log), trapped and held, walking / standing starts:
  v8  model_20000   78% / 83%   falls 1% / 0%
  v10 model_20799   81% / 84%   falls 0%
  v11 model_22200   81% / 86%   falls 0%   (best of v11; v10 one iteration on, model_20800, scored 83/84 -> ~2% noise)
Use v10 or this; they are tied within noise.
