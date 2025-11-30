import speech_recognition as sr
from gtts import gTTS
import playsound
import os
import tempfile
import datetime
import time


listener = sr.Recognizer()

def speak(text):
    """Speak text aloud using Google Text-to-Speech and show it."""
    print(f"Assistant: {text}")

    try:
    
        tts = gTTS(text=text, lang='en')
        with tempfile.NamedTemporaryFile(delete=True) as fp:
            tts.save("temp_voice.mp3")
            playsound.playsound("temp_voice.mp3")
            os.remove("temp_voice.mp3")
    except Exception as e:
        print("Error speaking:", e)

def listen_command():
    """Listen to user's voice and convert it to text."""
    with sr.Microphone() as source:
        print("\nListening... Speak now!")
        listener.adjust_for_ambient_noise(source, duration=0.5)
        audio = listener.listen(source)

        try:
            command = listener.recognize_google(audio)
            command = command.lower()
            print(f"You said: {command}")
            return command
        except sr.UnknownValueError:
            speak("Sorry, I didn’t catch that. Please repeat.")
            return ""
        except sr.RequestError:
            speak("Network error. Please check your internet connection.")
            return ""

def process_command(command):
    """Respond to recognized voice commands."""
    if "hello" in command or "hi" in command:
        speak("Hello there! How are you doing today?")
    elif "how are you" in command:
        speak("I’m doing great, thank you for asking!")
    elif "good morning" in command:
        speak("Good morning! Hope you have a wonderful day.")
    elif "good evening" in command:
        speak("Good evening! How was your day?")
    elif "time" in command:
        current_time = datetime.datetime.now().strftime("%I:%M %p")
        speak(f"The time is {current_time}.")
    elif "your name" in command:
        speak("I am your personal speech recognition assistant.")
    elif "thank you" in command:
        speak("You're welcome!")
    elif "stop" in command or "exit" in command or "bye" in command:
        speak("Goodbye! Have a wonderful day ahead.")
        return False
    elif command != "":
        speak("Sorry, I can only respond to simple commands like hello, time, or exit.")
    return True

def main():
    speak("Hello! I am your speech recognition assistant. You can start talking now.")
    active = True
    while active:
        command = listen_command()
        if command.strip() == "":
            continue
        active = process_command(command)

if __name__ == "__main__":
    main()
