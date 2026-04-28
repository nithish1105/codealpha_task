document.addEventListener('DOMContentLoaded', () => {
  const dropZone = document.getElementById('dropZone');
  const audioInput = document.getElementById('audioInput');
  const fileInfo = document.getElementById('fileInfo');
  const fileName = document.getElementById('fileName');
  const clearFileBtn = document.getElementById('clearFile');
  const audioPreview = document.getElementById('audioPreview');
  const predictBtn = document.getElementById('predictBtn');
  
  const loadingState = document.getElementById('loading');
  const errorState = document.getElementById('errorState');
  const errorMessage = document.getElementById('errorMessage');
  const resultState = document.getElementById('result');
  const emotionLabel = document.getElementById('emotionLabel');
  const confidenceLabel = document.getElementById('confidenceLabel');
  const confidenceProgress = document.getElementById('confidenceProgress');

  let currentFile = null;

  // Drag & Drop logic
  dropZone.addEventListener('click', () => audioInput.click());

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });

  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });

  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  });

  audioInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
      handleFileSelect(e.target.files[0]);
    }
  });

  clearFileBtn.addEventListener('click', () => {
    currentFile = null;
    audioInput.value = '';
    dropZone.classList.remove('hidden');
    fileInfo.classList.add('hidden');
    audioPreview.classList.add('hidden');
    audioPreview.src = '';
    predictBtn.disabled = true;
    hideAllStates();
  });

  function handleFileSelect(file) {
    if (!file.type.startsWith('audio/')) {
      showError('Please upload a valid audio file (.wav, .mp3)');
      return;
    }
    currentFile = file;
    fileName.textContent = file.name;
    dropZone.classList.add('hidden');
    fileInfo.classList.remove('hidden');
    
    const url = URL.createObjectURL(file);
    audioPreview.src = url;
    audioPreview.classList.remove('hidden');
    predictBtn.disabled = false;
    hideAllStates();
  }

  function hideAllStates() {
    loadingState.classList.add('hidden');
    errorState.classList.add('hidden');
    resultState.classList.add('hidden');
  }

  function showError(msg) {
    hideAllStates();
    errorMessage.textContent = msg;
    errorState.classList.remove('hidden');
  }

  // Predict logic
  predictBtn.addEventListener('click', async () => {
    if (!currentFile) return;

    hideAllStates();
    loadingState.classList.remove('hidden');
    predictBtn.disabled = true;

    try {
      const formData = new FormData();
      formData.append('audio', currentFile);

      // Call local python Flask server
      const response = await fetch('http://127.0.0.1:5001/predict', {
        method: 'POST',
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || 'Server error occurred');
      }

      // Success
      loadingState.classList.add('hidden');
      resultState.classList.remove('hidden');
      
      emotionLabel.textContent = data.emotion;
      confidenceLabel.textContent = data.confidence.toFixed(1) + '%';
      
      // Small animation delay for the progress bar
      setTimeout(() => {
        confidenceProgress.style.width = data.confidence + '%';
      }, 100);

    } catch (err) {
      console.error(err);
      showError(err.message || 'Server error occurred');
    } finally {
      predictBtn.disabled = false;
    }
  });
});
