import os
import pyautogui
import subprocess
import numpy as np
import time

# Load label classes (generated during training)
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))
LABELS_PATH = os.path.join(MODEL_DIR, 'label_classes.npy')
LABELS = np.load(LABELS_PATH, allow_pickle=True)

def move_mouse(dx, dy):
    """Move mouse relative to current position."""
    x, y = pyautogui.position()
    pyautogui.moveTo(x + dx, y + dy, duration=0.0)

def left_click():
    pyautogui.click()

def right_click():
    pyautogui.click(button='right')

def volume_up():
    pyautogui.press('volumeup')

def volume_down():
    pyautogui.press('volumedown')

def play_pause():
    pyautogui.press('playpause')

def next_track():
    pyautogui.press('nexttrack')

def prev_track():
    pyautogui.press('prevtrack')

def take_screenshot():
    screenshot_path = os.path.join(os.getenv('USERPROFILE'), 'Desktop', f'screenshot_{int(time.time())}.png')
    pyautogui.screenshot(screenshot_path)
    print(f"Screenshot saved to {screenshot_path}")

def open_browser():
    # Open default browser to a home page
    subprocess.Popen(['cmd', '/c', 'start', 'https://www.google.com'])

def lock_computer():
    # Windows lock command
    subprocess.Popen(['rundll32.exe', 'user32.dll,LockWorkStation'])

def scroll(up=True):
    amount = 200 if up else -200
    pyautogui.scroll(amount)

def alt_tab():
    pyautogui.keyDown('alt')
    pyautogui.press('tab')
    pyautogui.keyUp('alt')

# Mapping from gesture label (as in training) to action function(s)
# The label names should match the folder names used during data preparation.
GESTURE_ACTIONS = {
    'open_palm': lambda: None,  # Hand movement handled separately
    'index_finger_up': left_click,
    'index_middle_finger_up': right_click,
    'pinch': lambda: None,  # Drag handled with state machine in real_time
    'pinch_hold': lambda: None,  # Selection handled in real_time
    'thumb_up': volume_up,
    'thumb_down': volume_down,
    'victory_sign': play_pause,
    'three_fingers_up': next_track,
    'three_fingers_down': prev_track,
    'fist': lambda: None,  # Stop media – could send stop command
    'four_fingers_up': alt_tab,
    'open_palm_swipe_left': lambda: pyautogui.hotkey('win', 'ctrl', 'left'),
    'open_palm_swipe_right': lambda: pyautogui.hotkey('win', 'ctrl', 'right'),
    'ok_sign': take_screenshot,
    'rock_sign': open_browser,
    'closed_fist_hold': lock_computer,
    'five_fingers_spread': lambda: scroll(up=True),
    'five_fingers_close': lambda: scroll(up=False),
}

def execute_gesture(gesture_label, extra=None):
    """Execute the action associated with *gesture_label*.
    *extra* can be used to pass additional information (e.g., hand position for drag).
    """
    action = GESTURE_ACTIONS.get(gesture_label)
    if action:
        try:
            if extra is not None:
                action(extra)
            else:
                action()
        except Exception as e:
            print(f"Error executing action for {gesture_label}: {e}")
    else:
        print(f"No action mapped for gesture: {gesture_label}")
