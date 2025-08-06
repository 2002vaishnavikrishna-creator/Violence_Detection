from test import test_model

if __name__ == "__main__":
    test_video = r"C:\Users\hp\Desktop\VIOLENCE\SCVD\SCVD_converted\Test\Normal\t_n001_converted.mp4"
    result = test_model(test_video)
    print(f"Prediction: {result}")