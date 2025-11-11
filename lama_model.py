import cv2
import numpy as np
import base64
import re

def process_image(image_path: str, mask_data_url: str, output_path: str):
    """
    Applies inpainting to an image based on a Base64-encoded mask.
    
    This function uses OpenCV's inpainting as a lightweight and fast
    alternative to a full AI model, making it ideal for Render's free tier.
    """
    try:
        # 1. Read the source image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Could not read source image.")

        # 2. Decode the Base64 mask string
        # The string is a data URL: "data:image/png;base64,iVBOR..."
        # We need to strip the header and decode the Base64 part.
        mask_base64 = re.sub('^data:image/.+;base64,', '', mask_data_url)
        mask_data = base64.b64decode(mask_base64)
        
        # 3. Convert mask data to an OpenCV image
        mask_np_arr = np.frombuffer(mask_data, np.uint8)
        # Decode as a grayscale image (single channel)
        mask = cv2.imdecode(mask_np_arr, cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            raise ValueError("Could not decode mask data.")
            
        # Ensure mask is 8-bit single channel (binarize it just in case)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)

        # 4. Apply the inpainting algorithm
        # cv2.INPAINT_NS (Navier-Stokes) is often better for this than cv2.INPAINT_TELEA
        inpainted_img = cv2.inpaint(
            src=img,
            inpaintMask=mask,
            inpaintRadius=3,  # Pixel radius for inpainting
            flags=cv2.INPAINT_NS
        )

        # 5. Save the processed image to the specified output path
        cv2.imwrite(output_path, inpainted_img)
        
        print(f"Successfully processed image and saved to {output_path}")

    except Exception as e:
        print(f"Error in lama_model.py: {e}")
        # Re-raise the exception to be caught by the FastAPI endpoint
        raise