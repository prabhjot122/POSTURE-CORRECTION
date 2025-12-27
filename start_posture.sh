#!/bin/bash

# 1. Load the Loopback Driver
sudo modprobe v4l2loopback video_nr=10 card_label="PostureCam" exclusive_caps=1

# 2. Start the Camera Stream (Run in background with &)
# We use 'nohup' to ensure it stays running
nohup rpicam-vid -t 0 --width 1280 --height 720 --framerate 30 --codec yuv420 --nopreview -o - | ffmpeg -f rawvideo -pix_fmt yuv420p -s 1280x720 -r 30 -i - -f v4l2 -pix_fmt yuv420p /dev/video10 > /dev/null 2>&1 &

# Give the camera a few seconds to initialize
sleep 5

# 3. Activate Conda and Run Python
# This block is required to initialize conda in a script
source /home/pabbo123/miniforge3/etc/profile.d/conda.sh  # <--- CHECK THIS PATH
conda activate posture_env

# Navigate to project folder
cd /home/pabbo123/Desktop/backup/POSTURE_CORRECTION/

# Run the application
# Added --host 0.0.0.0 so it is accessible externally
python detect.py 10 --http --debug
