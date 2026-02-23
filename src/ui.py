import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from config import *

# Try to load font
try:
    FONT_PATH = "arial.ttf"
    title_font = ImageFont.truetype(FONT_PATH, 36)
    name_font = ImageFont.truetype(FONT_PATH, 48)
except:
    title_font = None
    name_font = None
    print("Using OpenCV default font")

def create_display(live_frame, celeb_image=None, celeb_name=None, mode="detect"):
    """
    Build 1280x720 display with banner and split screen
    """
    # Resize live frame for left panel
    left_panel = cv2.resize(live_frame, (DISPLAY_WIDTH//2, DISPLAY_HEIGHT - BANNER_HEIGHT))

    # Prepare right panel
    if celeb_image is not None and celeb_name is not None:
        right_panel = celeb_image.copy()
    else:
        # Placeholder
        right_panel = np.full((DISPLAY_HEIGHT - BANNER_HEIGHT, DISPLAY_WIDTH//2, 3), 
                              fill_value=64, dtype=np.uint8)
        
        # Show appropriate message
        if mode == "detect":
            msg = "Look into the camera"
        elif mode == "scan":
            msg = "Scanning..."
        else:
            msg = "Processing..."
            
        # Draw message
        if name_font:
            # Use PIL for better text
            pil_img = Image.fromarray(cv2.cvtColor(right_panel, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            # Center the text
            bbox = draw.textbbox((0, 0), msg, font=name_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            text_x = (right_panel.shape[1] - text_width) // 2
            text_y = (right_panel.shape[0] - text_height) // 2
            draw.text((text_x, text_y), msg, font=name_font, fill=(255, 255, 255))
            right_panel = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            # OpenCV fallback
            cv2.putText(right_panel, msg, 
                       (50, right_panel.shape[0]//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    # Add celebrity name if provided
    if celeb_name is not None:
        if name_font:
            pil_img = Image.fromarray(cv2.cvtColor(right_panel, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            bbox = draw.textbbox((0, 0), celeb_name, font=name_font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            text_x = (right_panel.shape[1] - text_width) // 2
            text_y = right_panel.shape[0] - text_height - 30
            # Add background
            draw.rectangle([text_x-10, text_y-10, text_x+text_width+10, text_y+text_height+10],
                          fill=(0, 0, 0, 180))
            draw.text((text_x, text_y), celeb_name, font=name_font, fill=(255, 255, 255))
            right_panel = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Combine panels
    bottom_panel = cv2.hconcat([left_panel, right_panel])

    # Create banner
    banner = np.full((BANNER_HEIGHT, DISPLAY_WIDTH, 3), THEME_COLOR, dtype=np.uint8)
    if title_font:
        banner_pil = Image.fromarray(cv2.cvtColor(banner, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(banner_pil)
        text = "Department of Statistics Open House"
        bbox = draw.textbbox((0, 0), text, font=title_font)
        text_width = bbox[2] - bbox[0]
        text_x = (DISPLAY_WIDTH - text_width) // 2
        text_y = (BANNER_HEIGHT - (bbox[3] - bbox[1])) // 2
        draw.text((text_x, text_y), text, font=title_font, fill=(255, 255, 255))
        banner = cv2.cvtColor(np.array(banner_pil), cv2.COLOR_RGB2BGR)

    # Combine banner and bottom
    full_display = cv2.vconcat([banner, bottom_panel])
    return full_display

def draw_face_box(frame, location):
    """Draw a box around the face"""
    top, right, bottom, left = [int(v * 4) for v in location]
    cv2.rectangle(frame, (left, top), (right, bottom), BOX_COLOR, 2)