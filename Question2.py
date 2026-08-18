import Question1

#reading sine_1
filename_sine_1 = "sine_1.wav"
sine_1, fs_sine_1 = Question1.read_audio(filename_sine_1)

#reading sine_2
filename_sine_2 = "sine_2.wav"
sine_2, fs_sine_2 = Question1.read_audio(filename_sine_2)

#Sampling frequencys
print(f"Sampling frequency: {fs_sine_1} Hz")
print(f"Sampling frequency: {fs_sine_2} Hz")

Question1.analyze_audio(sine_1,fs_sine_1)
Question1.zoom_analyze_audio(sine_1,fs_sine_1,0.01)


Question1.analyze_audio(sine_2,fs_sine_2)
Question1.zoom_analyze_audio(sine_2,fs_sine_2,0.01)
Question1.zoom_analyze_audio(sine_2,fs_sine_2,0.01,0.66)


