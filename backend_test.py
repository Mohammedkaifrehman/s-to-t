import requests
import sys
import base64
import json
from datetime import datetime
from io import BytesIO
from PIL import Image
import numpy as np

class SignLanguageAPITester:
    def __init__(self, base_url="https://gestcomm.preview.emergentagent.com"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api"
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = []

    def log_test(self, name, success, details=""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {name} - PASSED")
        else:
            print(f"❌ {name} - FAILED: {details}")
        
        self.test_results.append({
            "test": name,
            "success": success,
            "details": details
        })

    def create_test_image(self):
        """Create a simple test image as base64"""
        # Create a simple 640x480 RGB image
        img = Image.new('RGB', (640, 480), color='white')
        
        # Convert to base64
        buffer = BytesIO()
        img.save(buffer, format='JPEG')
        img_bytes = buffer.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        return f"data:image/jpeg;base64,{img_base64}"

    def test_root_endpoint(self):
        """Test basic API root endpoint"""
        try:
            response = requests.get(f"{self.api_url}/", timeout=10)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                expected_message = "Sign Language Recognition API"
                if data.get("message") == expected_message:
                    self.log_test("Root endpoint", True)
                else:
                    self.log_test("Root endpoint", False, f"Unexpected message: {data}")
            else:
                self.log_test("Root endpoint", False, f"Status code: {response.status_code}")
                
        except Exception as e:
            self.log_test("Root endpoint", False, f"Exception: {str(e)}")

    def test_hand_detection(self):
        """Test hand detection endpoint"""
        try:
            test_image = self.create_test_image()
            payload = {"image_data": test_image}
            
            response = requests.post(f"{self.api_url}/detect-hand", 
                                   json=payload, 
                                   headers={'Content-Type': 'application/json'},
                                   timeout=15)
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ["detected", "landmarks", "bbox"]
                
                if all(field in data for field in required_fields):
                    # For test image, we expect no hand detected
                    if data["detected"] == False:
                        self.log_test("Hand detection", True)
                    else:
                        self.log_test("Hand detection", True, "Detected hand in test image (unexpected but valid)")
                else:
                    self.log_test("Hand detection", False, f"Missing fields in response: {data}")
            else:
                self.log_test("Hand detection", False, f"Status code: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Hand detection", False, f"Exception: {str(e)}")

    def test_letter_prediction(self):
        """Test letter prediction endpoint"""
        try:
            test_image = self.create_test_image()
            payload = {"image_data": test_image}
            
            response = requests.post(f"{self.api_url}/predict-letter", 
                                   json=payload, 
                                   headers={'Content-Type': 'application/json'},
                                   timeout=15)
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ["letter", "confidence", "all_predictions"]
                
                if all(field in data for field in required_fields):
                    # Check if letter is valid (A-Z or ?)
                    valid_letters = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['?']
                    if data["letter"] in valid_letters:
                        # Check confidence is between 0 and 1
                        if 0 <= data["confidence"] <= 1:
                            # Check all_predictions has 26 letters
                            if len(data["all_predictions"]) == 26:
                                self.log_test("Letter prediction", True)
                            else:
                                self.log_test("Letter prediction", False, f"all_predictions should have 26 letters, got {len(data['all_predictions'])}")
                        else:
                            self.log_test("Letter prediction", False, f"Invalid confidence: {data['confidence']}")
                    else:
                        self.log_test("Letter prediction", False, f"Invalid letter: {data['letter']}")
                else:
                    self.log_test("Letter prediction", False, f"Missing fields in response: {data}")
            else:
                self.log_test("Letter prediction", False, f"Status code: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Letter prediction", False, f"Exception: {str(e)}")

    def test_dataset_stats(self):
        """Test dataset statistics endpoint"""
        try:
            response = requests.get(f"{self.api_url}/dataset/stats", timeout=10)
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ["total_samples", "samples_per_label"]
                
                if all(field in data for field in required_fields):
                    # Check if samples_per_label has all 26 letters
                    expected_labels = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
                    actual_labels = set(data["samples_per_label"].keys())
                    
                    if expected_labels == actual_labels:
                        # Check if total_samples matches sum of individual counts
                        total_from_labels = sum(data["samples_per_label"].values())
                        if data["total_samples"] == total_from_labels:
                            self.log_test("Dataset stats", True)
                        else:
                            self.log_test("Dataset stats", False, f"Total mismatch: {data['total_samples']} vs {total_from_labels}")
                    else:
                        missing = expected_labels - actual_labels
                        extra = actual_labels - expected_labels
                        self.log_test("Dataset stats", False, f"Label mismatch - Missing: {missing}, Extra: {extra}")
                else:
                    self.log_test("Dataset stats", False, f"Missing fields in response: {data}")
            else:
                self.log_test("Dataset stats", False, f"Status code: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Dataset stats", False, f"Exception: {str(e)}")

    def test_dataset_save(self):
        """Test dataset save endpoint"""
        try:
            test_image = self.create_test_image()
            test_label = "A"
            
            response = requests.post(f"{self.api_url}/dataset/save?label={test_label}", 
                                   json={"image_data": test_image}, 
                                   headers={'Content-Type': 'application/json'},
                                   timeout=15)
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ["success", "filename"]
                
                if all(field in data for field in required_fields):
                    if data["success"] == True:
                        self.log_test("Dataset save", True)
                    else:
                        self.log_test("Dataset save", False, f"Success field is False: {data}")
                else:
                    self.log_test("Dataset save", False, f"Missing fields in response: {data}")
            else:
                self.log_test("Dataset save", False, f"Status code: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Dataset save", False, f"Exception: {str(e)}")

    def test_model_training(self):
        """Test model training endpoint"""
        try:
            response = requests.post(f"{self.api_url}/train", 
                                   headers={'Content-Type': 'application/json'},
                                   timeout=20)
            
            success = response.status_code == 200
            
            if success:
                data = response.json()
                required_fields = ["status", "message"]
                
                if all(field in data for field in required_fields):
                    valid_statuses = ["completed", "insufficient_data"]
                    if data["status"] in valid_statuses:
                        if data["status"] == "completed" and "accuracy" in data:
                            if 0 <= data["accuracy"] <= 1:
                                self.log_test("Model training", True)
                            else:
                                self.log_test("Model training", False, f"Invalid accuracy: {data['accuracy']}")
                        else:
                            self.log_test("Model training", True, f"Status: {data['status']}")
                    else:
                        self.log_test("Model training", False, f"Invalid status: {data['status']}")
                else:
                    self.log_test("Model training", False, f"Missing fields in response: {data}")
            else:
                self.log_test("Model training", False, f"Status code: {response.status_code}, Response: {response.text}")
                
        except Exception as e:
            self.log_test("Model training", False, f"Exception: {str(e)}")

    def run_all_tests(self):
        """Run all API tests"""
        print(f"🚀 Starting SignSpeak API Tests")
        print(f"📍 Testing endpoint: {self.api_url}")
        print("=" * 50)
        
        # Test all endpoints
        self.test_root_endpoint()
        self.test_hand_detection()
        self.test_letter_prediction()
        self.test_dataset_stats()
        self.test_dataset_save()
        self.test_model_training()
        
        # Print summary
        print("\n" + "=" * 50)
        print(f"📊 Test Results: {self.tests_passed}/{self.tests_run} passed")
        
        if self.tests_passed == self.tests_run:
            print("🎉 All tests passed!")
            return True
        else:
            print("⚠️  Some tests failed. Check details above.")
            return False

def main():
    tester = SignLanguageAPITester()
    success = tester.run_all_tests()
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())