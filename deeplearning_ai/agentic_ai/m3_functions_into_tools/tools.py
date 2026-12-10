"""
The plain Python functions the LLM gets as tools (from the M3 "Turning functions into tools" lab).

aisuite builds each tool's schema from the function's name, signature and docstring,
so the docstrings here are part of the prompt: keep them precise.
"""

from datetime import datetime

import qrcode
import requests
from qrcode.image.styledpil import StyledPilImage


def get_current_time():
    """
    Returns the current time as a string.
    """
    return datetime.now().strftime("%H:%M:%S")


def get_weather_from_ip():
    """
    Gets the current, high, and low temperature in Fahrenheit for the user's
    location and returns it to the user.
    """
    # Location from the public IP address, then the forecast for those coordinates.
    lat, lon = requests.get("https://ipinfo.io/json", timeout=10).json()["loc"].split(",")
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m",
        "daily": "temperature_2m_max,temperature_2m_min",
        "temperature_unit": "fahrenheit",
        "timezone": "auto",
    }
    weather_data = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=10).json()
    return (
        f"Current: {weather_data['current']['temperature_2m']}°F, "
        f"High: {weather_data['daily']['temperature_2m_max'][0]}°F, "
        f"Low: {weather_data['daily']['temperature_2m_min'][0]}°F"
    )


def write_txt_file(file_path: str, content: str):
    """
    Write a string into a .txt file (overwrites if exists).
    Args:
        file_path (str): Destination path.
        content (str): Text to write.
    Returns:
        str: Path to the written file.
    """
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    return file_path


def generate_qr_code(data: str, filename: str, image_path: str):
    """Generate a QR code image given data and an image path.

    Args:
        data: Text or URL to encode
        filename: Name for the output PNG file (without extension)
        image_path: Path to the image to be used in the QR code
    """
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H)
    qr.add_data(data)
    img = qr.make_image(image_factory=StyledPilImage, embedded_image_path=image_path)
    output_file = f"{filename}.png"
    img.save(output_file)
    return f"QR code saved as {output_file} containing: {data[:50]}..."


ALL_TOOLS = [get_current_time, get_weather_from_ip, write_txt_file, generate_qr_code]

# Hand-written schema for the "manual" demo: what aisuite generates for get_current_time.
GET_CURRENT_TIME_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_current_time",
        "description": "Returns the current time as a string.",
        "parameters": {},
    },
}
