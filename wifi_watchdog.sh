#!/bin/bash

# Get the name of the currently active connection
CURRENT_CONNECTION=$(nmcli -t -f NAME connection show --active)

# Case 1: We are connected to the Hotspot. 
# Do nothing (User is configuring the device).
if echo "$CURRENT_CONNECTION" | grep -q "PostureHotspot"; then
    exit 0
fi

# Case 2: We are connected to some other Wi-Fi (Home Internet).
# Do nothing (Everything is working).
if [ -n "$CURRENT_CONNECTION" ]; then
    exit 0
fi

# Case 3: NO Connection found! (Home Wi-Fi failed or out of range).
# EMERGENCY: Turn on the Hotspot so the user can connect.
nmcli connection up PostureHotspot
