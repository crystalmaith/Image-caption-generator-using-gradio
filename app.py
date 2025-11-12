import os
import torch
import gradio as gr
from PIL import Image
from transformers import pipeline

# ---- Model Setup ----
MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"

def _get_device():
    try:
        return 0 if torch.cuda.is_available() else -1
    except Exception:
        return -1

# Initialize pipeline once at startup for performance
try:
    CAPTIONER = pipeline(
        task="image-to-text",
        model=MODEL_ID,
        device=_get_device(),
    )
except Exception as e:
    CAPTIONER = None
    STARTUP_ERROR = str(e)
else:
    STARTUP_ERROR = None

# ---- Inference ----

def generate_caption(img: Image.Image) -> str:
    if STARTUP_ERROR is not None:
        return f"Model failed to load: {STARTUP_ERROR}"

    if img is None:
        return "Please upload an image first."

    try:
        # Ensure image is in RGB mode
        if getattr(img, "mode", None) not in ("RGB", "RGBA"):
            img = img.convert("RGB")

        # Simplified generation without unsupported parameters
        outputs = CAPTIONER(img)
        
        # The output is a list of dicts with 'generated_text' key
        if not outputs or not isinstance(outputs, list) or not outputs[0].get('generated_text'):
            return "Could not generate a caption for this image."            
        caption = outputs[0]["generated_text"].strip()
        return caption if caption else "Could not generate a caption for this image."
        
    except Exception as e:
        return f"Error during caption generation: {str(e)}"

# ---- UI ----

TITLE = "AI Image Captioning App"
DESCRIPTION = "Upload an image and let AI describe it in natural language!"

with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Image", sources=["upload", "clipboard", "webcam"], height=350)
            generate_btn = gr.Button("Generate Caption", variant="primary")
        with gr.Column():
            caption_output = gr.Textbox(label="Generated Description", lines=3, interactive=False)

    # Wire events
    generate_btn.click(fn=generate_caption, inputs=image_input, outputs=caption_output)

    # Enable Gradio queue (v5 compatible)
    demo.queue()


def find_available_port(start_port=7860, max_attempts=10):
    import socket
    for port in range(start_port, start_port + max_attempts):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('127.0.0.1', port))
                return port
        except OSError:
            continue
    return start_port  # Return default if no port found

if __name__ == "__main__":
    port = find_available_port()
    print(f"Starting server on port {port}...")
    print(f"Access the app at: http://127.0.0.1:{port}")
    
    # Launch with automatic port selection
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        show_error=True
    )
