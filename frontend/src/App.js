import { useState, useRef, useEffect } from 'react';
import '@/App.css';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import axios from 'axios';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Progress } from '@/components/ui/progress';
import { Badge } from '@/components/ui/badge';
import { toast } from 'sonner';
import { Hand, Camera, Database, Brain, Volume2, Play, Pause, Download } from 'lucide-react';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const SignLanguageApp = () => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [currentMode, setCurrentMode] = useState('recognize');
  const [prediction, setPrediction] = useState(null);
  const [handDetected, setHandDetected] = useState(false);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [selectedLabel, setSelectedLabel] = useState('A');
  const [datasetStats, setDatasetStats] = useState(null);
  const [isCapturing, setIsCapturing] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const recognitionIntervalRef = useRef(null);

  const LABELS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

  useEffect(() => {
    return () => {
      stopCamera();
      if (recognitionIntervalRef.current) {
        clearInterval(recognitionIntervalRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (currentMode === 'capture') {
      fetchDatasetStats();
    }
  }, [currentMode]);

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setIsStreaming(true);
        
        if (currentMode === 'recognize') {
          startRecognitionLoop();
        }
      }
    } catch (err) {
      toast.error('Failed to access camera: ' + err.message);
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach(track => track.stop());
      videoRef.current.srcObject = null;
      setIsStreaming(false);
    }
    if (recognitionIntervalRef.current) {
      clearInterval(recognitionIntervalRef.current);
      recognitionIntervalRef.current = null;
    }
  };

  const captureFrame = () => {
    if (!videoRef.current || !canvasRef.current) return null;
    
    const canvas = canvasRef.current;
    const video = videoRef.current;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);
    
    return canvas.toDataURL('image/jpeg', 0.8);
  };

  const startRecognitionLoop = () => {
    if (recognitionIntervalRef.current) {
      clearInterval(recognitionIntervalRef.current);
    }
    
    recognitionIntervalRef.current = setInterval(async () => {
      const imageData = captureFrame();
      if (imageData) {
        await detectAndPredict(imageData);
      }
    }, 500); // Run every 500ms
  };

  const detectAndPredict = async (imageData) => {
    try {
      // First detect hand
      const detectRes = await axios.post(`${API}/detect-hand`, {
        image_data: imageData
      });
      
      setHandDetected(detectRes.data.detected);
      
      if (detectRes.data.detected) {
        // Then predict letter
        const predictRes = await axios.post(`${API}/predict-letter`, {
          image_data: imageData
        });
        
        setPrediction(predictRes.data);
        
        // Add to history (keep last 10)
        setPredictionHistory(prev => {
          const newHistory = [{
            letter: predictRes.data.letter,
            confidence: predictRes.data.confidence,
            timestamp: new Date().toISOString()
          }, ...prev];
          return newHistory.slice(0, 10);
        });
      } else {
        setPrediction(null);
      }
    } catch (err) {
      console.error('Prediction error:', err);
    }
  };

  const speakText = (text) => {
    if ('speechSynthesis' in window) {
      setIsSpeaking(true);
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.onend = () => setIsSpeaking(false);
      window.speechSynthesis.speak(utterance);
    } else {
      toast.error('Text-to-speech not supported in this browser');
    }
  };

  const speakHistory = () => {
    const text = predictionHistory.map(h => h.letter).join(' ');
    if (text) {
      speakText(text);
    } else {
      toast.error('No predictions to speak');
    }
  };

  const captureDatasetSample = async () => {
    if (!videoRef.current) {
      toast.error('Camera not started');
      return;
    }
    
    setIsCapturing(true);
    const imageData = captureFrame();
    
    try {
      await axios.post(`${API}/dataset/save?label=${selectedLabel}`, {
        image_data: imageData
      });
      
      toast.success(`Saved sample for letter ${selectedLabel}`);
      await fetchDatasetStats();
    } catch (err) {
      toast.error('Failed to save sample: ' + err.message);
    } finally {
      setIsCapturing(false);
    }
  };

  const fetchDatasetStats = async () => {
    try {
      const res = await axios.get(`${API}/dataset/stats`);
      setDatasetStats(res.data);
    } catch (err) {
      console.error('Failed to fetch dataset stats:', err);
    }
  };

  const trainModel = async () => {
    try {
      toast.info('Starting training...');
      const res = await axios.post(`${API}/train`);
      
      if (res.data.status === 'completed') {
        toast.success(`Training completed! Accuracy: ${(res.data.accuracy * 100).toFixed(1)}%`);
      } else {
        toast.warning(res.data.message);
      }
    } catch (err) {
      toast.error('Training failed: ' + err.message);
    }
  };

  const handleModeChange = (mode) => {
    if (recognitionIntervalRef.current) {
      clearInterval(recognitionIntervalRef.current);
      recognitionIntervalRef.current = null;
    }
    setCurrentMode(mode);
    if (mode === 'recognize' && isStreaming) {
      startRecognitionLoop();
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-teal-50">
      <div className="container mx-auto px-4 py-8 max-w-7xl">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <Hand className="w-10 h-10 text-teal-600" />
            <h1 className="text-5xl font-bold text-gray-900" style={{ fontFamily: 'Space Grotesk, sans-serif' }}>
              SignSpeak
            </h1>
          </div>
          <p className="text-lg text-gray-600" style={{ fontFamily: 'Inter, sans-serif' }}>
            Real-time Sign Language Recognition with AI
          </p>
        </div>

        {/* Main Content */}
        <Tabs value={currentMode} onValueChange={handleModeChange} className="w-full">
          <TabsList className="grid w-full max-w-2xl mx-auto grid-cols-3 mb-8">
            <TabsTrigger value="recognize" data-testid="tab-recognize">
              <Brain className="w-4 h-4 mr-2" />
              Recognize
            </TabsTrigger>
            <TabsTrigger value="capture" data-testid="tab-capture">
              <Database className="w-4 h-4 mr-2" />
              Capture Data
            </TabsTrigger>
            <TabsTrigger value="demo" data-testid="tab-demo">
              <Play className="w-4 h-4 mr-2" />
              Demo
            </TabsTrigger>
          </TabsList>

          {/* Recognition Mode */}
          <TabsContent value="recognize" data-testid="recognize-panel">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Video Feed */}
              <Card className="lg:col-span-2 backdrop-blur-sm bg-white/80">
                <CardHeader>
                  <CardTitle className="flex items-center justify-between">
                    <span>Live Camera Feed</span>
                    <Badge variant={handDetected ? "default" : "secondary"} data-testid="hand-status-badge">
                      {handDetected ? '✓ Hand Detected' : '○ No Hand'}
                    </Badge>
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="relative rounded-lg overflow-hidden bg-gray-900" style={{ aspectRatio: '4/3' }}>
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      className="w-full h-full object-cover"
                      data-testid="video-feed"
                    />
                    <canvas ref={canvasRef} className="hidden" />
                    
                    {!isStreaming && (
                      <div className="absolute inset-0 flex items-center justify-center bg-gray-800/50">
                        <Button 
                          size="lg" 
                          onClick={startCamera}
                          data-testid="start-camera-btn"
                          className="bg-teal-600 hover:bg-teal-700"
                        >
                          <Camera className="w-5 h-5 mr-2" />
                          Start Camera
                        </Button>
                      </div>
                    )}
                  </div>
                  
                  {isStreaming && (
                    <div className="mt-4 flex gap-2">
                      <Button 
                        onClick={stopCamera} 
                        variant="outline"
                        data-testid="stop-camera-btn"
                      >
                        <Pause className="w-4 h-4 mr-2" />
                        Stop Camera
                      </Button>
                      <Button 
                        onClick={speakHistory} 
                        disabled={predictionHistory.length === 0 || isSpeaking}
                        data-testid="speak-btn"
                        className="bg-blue-600 hover:bg-blue-700"
                      >
                        <Volume2 className="w-4 h-4 mr-2" />
                        Speak Text
                      </Button>
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Predictions */}
              <div className="space-y-6">
                {/* Current Prediction */}
                <Card className="backdrop-blur-sm bg-white/80">
                  <CardHeader>
                    <CardTitle>Current Prediction</CardTitle>
                  </CardHeader>
                  <CardContent>
                    {prediction ? (
                      <div className="text-center">
                        <div 
                          className="text-8xl font-bold text-teal-600 mb-4" 
                          data-testid="predicted-letter"
                        >
                          {prediction.letter}
                        </div>
                        <div className="text-sm text-gray-600 mb-2">Confidence</div>
                        <Progress 
                          value={prediction.confidence * 100} 
                          className="h-3"
                          data-testid="confidence-bar"
                        />
                        <div className="text-lg font-semibold mt-2" data-testid="confidence-value">
                          {(prediction.confidence * 100).toFixed(1)}%
                        </div>
                      </div>
                    ) : (
                      <div className="text-center text-gray-400 py-8" data-testid="no-prediction">
                        {isStreaming ? 'Show a hand sign' : 'Start camera to begin'}
                      </div>
                    )}
                  </CardContent>
                </Card>

                {/* Prediction History */}
                <Card className="backdrop-blur-sm bg-white/80">
                  <CardHeader>
                    <CardTitle>Recent Predictions</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="space-y-2" data-testid="prediction-history">
                      {predictionHistory.length === 0 ? (
                        <div className="text-gray-400 text-sm text-center py-4">
                          No predictions yet
                        </div>
                      ) : (
                        predictionHistory.map((pred, idx) => (
                          <div 
                            key={idx} 
                            className="flex items-center justify-between p-2 bg-gray-50 rounded"
                            data-testid={`history-item-${idx}`}
                          >
                            <span className="text-2xl font-bold text-teal-600">{pred.letter}</span>
                            <span className="text-sm text-gray-500">
                              {(pred.confidence * 100).toFixed(0)}%
                            </span>
                          </div>
                        ))
                      )}
                    </div>
                  </CardContent>
                </Card>
              </div>
            </div>
          </TabsContent>

          {/* Capture Mode */}
          <TabsContent value="capture" data-testid="capture-panel">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              {/* Video Feed */}
              <Card className="lg:col-span-2 backdrop-blur-sm bg-white/80">
                <CardHeader>
                  <CardTitle>Capture Training Data</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="relative rounded-lg overflow-hidden bg-gray-900" style={{ aspectRatio: '4/3' }}>
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      className="w-full h-full object-cover"
                      data-testid="capture-video-feed"
                    />
                    
                    {!isStreaming && (
                      <div className="absolute inset-0 flex items-center justify-center bg-gray-800/50">
                        <Button 
                          size="lg" 
                          onClick={startCamera}
                          data-testid="start-capture-camera-btn"
                          className="bg-teal-600 hover:bg-teal-700"
                        >
                          <Camera className="w-5 h-5 mr-2" />
                          Start Camera
                        </Button>
                      </div>
                    )}
                  </div>
                  
                  {isStreaming && (
                    <div className="mt-4 space-y-4">
                      <div>
                        <label className="text-sm font-medium mb-2 block">Select Letter to Capture</label>
                        <div className="grid grid-cols-13 gap-1 max-w-full overflow-x-auto">
                          {LABELS.map(label => (
                            <Button
                              key={label}
                              variant={selectedLabel === label ? "default" : "outline"}
                              size="sm"
                              onClick={() => setSelectedLabel(label)}
                              data-testid={`label-btn-${label}`}
                              className="h-10"
                            >
                              {label}
                            </Button>
                          ))}
                        </div>
                      </div>
                      
                      <div className="flex gap-2">
                        <Button 
                          onClick={captureDatasetSample}
                          disabled={isCapturing}
                          data-testid="capture-sample-btn"
                          className="bg-blue-600 hover:bg-blue-700"
                        >
                          <Camera className="w-4 h-4 mr-2" />
                          Capture {selectedLabel}
                        </Button>
                        <Button 
                          onClick={stopCamera} 
                          variant="outline"
                          data-testid="stop-capture-btn"
                        >
                          Stop Camera
                        </Button>
                      </div>
                    </div>
                  )}
                </CardContent>
              </Card>

              {/* Dataset Stats */}
              <div className="space-y-6">
                <Card className="backdrop-blur-sm bg-white/80">
                  <CardHeader>
                    <CardTitle>Dataset Statistics</CardTitle>
                  </CardHeader>
                  <CardContent>
                    {datasetStats ? (
                      <div>
                        <div className="text-3xl font-bold text-teal-600 mb-4" data-testid="total-samples">
                          {datasetStats.total_samples}
                          <span className="text-sm text-gray-600 ml-2">Total Samples</span>
                        </div>
                        
                        <div className="space-y-2 max-h-96 overflow-y-auto">
                          {LABELS.map(label => (
                            <div key={label} className="flex items-center justify-between p-2 bg-gray-50 rounded">
                              <span className="font-semibold">{label}</span>
                              <Badge variant="secondary" data-testid={`count-${label}`}>
                                {datasetStats.samples_per_label[label] || 0}
                              </Badge>
                            </div>
                          ))}
                        </div>
                      </div>
                    ) : (
                      <div className="text-gray-400 text-center py-8">Loading stats...</div>
                    )}
                  </CardContent>
                </Card>

                <Card className="backdrop-blur-sm bg-white/80">
                  <CardHeader>
                    <CardTitle>Training</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <Button 
                      onClick={trainModel} 
                      className="w-full bg-gradient-to-r from-teal-600 to-blue-600 hover:from-teal-700 hover:to-blue-700"
                      data-testid="train-model-btn"
                    >
                      <Brain className="w-4 h-4 mr-2" />
                      Train Model
                    </Button>
                    <p className="text-xs text-gray-500 mt-2">
                      Trains a model on captured dataset. Requires at least 26 samples.
                    </p>
                  </CardContent>
                </Card>
              </div>
            </div>
          </TabsContent>

          {/* Demo Mode */}
          <TabsContent value="demo" data-testid="demo-panel">
            <Card className="max-w-3xl mx-auto backdrop-blur-sm bg-white/80">
              <CardHeader>
                <CardTitle>About SignSpeak</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <h3 className="text-lg font-semibold mb-2">Features</h3>
                  <ul className="list-disc list-inside space-y-1 text-gray-600">
                    <li>Real-time hand detection using MediaPipe</li>
                    <li>AI-powered sign language letter recognition (A-Z)</li>
                    <li>Text-to-speech for recognized letters</li>
                    <li>Dataset capture tool for custom training</li>
                    <li>Model training capabilities</li>
                  </ul>
                </div>
                
                <div>
                  <h3 className="text-lg font-semibold mb-2">How to Use</h3>
                  <ol className="list-decimal list-inside space-y-1 text-gray-600">
                    <li>Switch to <strong>Recognize</strong> tab and start camera</li>
                    <li>Show hand signs in front of camera</li>
                    <li>View real-time predictions and confidence scores</li>
                    <li>Use <strong>Speak Text</strong> to hear predictions</li>
                    <li>Use <strong>Capture Data</strong> tab to build custom dataset</li>
                    <li>Train models with captured data</li>
                  </ol>
                </div>

                <div className="bg-blue-50 p-4 rounded-lg">
                  <h3 className="text-lg font-semibold mb-2 text-blue-900">Tips</h3>
                  <ul className="list-disc list-inside space-y-1 text-blue-700">
                    <li>Ensure good lighting for better detection</li>
                    <li>Keep hand within camera frame</li>
                    <li>Hold sign steady for accurate prediction</li>
                    <li>Capture multiple samples per letter for better training</li>
                  </ul>
                </div>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
};

function App() {
  return (
    <div className="App">
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<SignLanguageApp />} />
        </Routes>
      </BrowserRouter>
    </div>
  );
}

export default App;
