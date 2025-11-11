import os
import uuid
import aiofiles
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Import the processing function from our model file
from lama_model import process_image

# Define the directory to store temporary uploads
UPLOADS_DIR = "uploads"

# Create the uploads directory if it doesn't exist
os.makedirs(UPLOADS_DIR, exist_ok=True)

app = FastAPI(title="AI Logo Remover API")

# --- CORS Middleware ---
# This is crucial to allow your Hostinger frontend
# to communicate with your Render.com backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (for demo)
    # For production, you might want to restrict this to your Hostinger domain:
    # allow_origins=["https_yourdomain.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    """
    Health check endpoint.
    This is the message you'll see at your .onrender.com URL.
    """
    return {"message": "AI Logo Remover API running"}


@app.post("/remove-logo")
async def remove_logo(
    image: UploadFile = File(...),
    mask: str = Form(...)  # Mask comes as a Base64 data URL string
):
    """
    The main endpoint to remove a logo.
    It accepts an image file and a Base64-encoded mask.
    """
    
    # Generate unique filenames to prevent conflicts
    unique_id = str(uuid.uuid4())
    file_ext = os.path.splitext(image.filename)[1]
    
    if file_ext not in [".png", ".jpg", ".jpeg", ".webp"]:
        raise HTTPException(status_code=400, detail="Invalid image format. Please use PNG, JPG, or WEBP.")

    image_path = os.path.join(UPLOADS_DIR, f"{unique_id}{file_ext}")
    processed_image_path = os.path.join(UPLOADS_DIR, f"{unique_id}_processed{file_ext}")

    try:
        # 1. Save the uploaded image
        async with aiofiles.open(image_path, 'wb') as out_file:
            content = await image.read()
            await out_file.write(content)
            
        # 2. Process the image using the mask
        # We pass the input path, mask string, and desired output path
        process_image(image_path, mask, processed_image_path)

        if not os.path.exists(processed_image_path):
            raise HTTPException(status_code=500, detail="Error processing image.")

        # 3. Return the processed image
        return FileResponse(
            path=processed_image_path,
            media_type=f"image/{file_ext.lstrip('.')}",
            filename=f"removed_logo_{unique_id}{file_ext}"
        )
        
    except Exception as e:
        print(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail="An internal server error occurred.")
        
    finally:
        # 4. Clean up files (Step 8 of your plan)
        # Auto-delete temp files after the request is finished
        if os.path.exists(image_path):
            os.remove(image_path)
        if os.path.exists(processed_image_path):
            os.remove(processed_image_path)