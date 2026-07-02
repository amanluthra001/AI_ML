document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const clearBtn = document.getElementById('clear-btn');
    const analyzeBtn = document.getElementById('analyze-btn');
    const resultSection = document.getElementById('result-section');
    const resultTitle = document.getElementById('result-title');
    const meterFill = document.getElementById('meter-fill');
    const confidenceVal = document.getElementById('confidence-val');

    let currentFile = null;

    // Handle Drag & Drop
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', (e) => {
        let dt = e.dataTransfer;
        let files = dt.files;
        handleFiles(files);
    });

    // Handle click to browse
    dropZone.addEventListener('click', (e) => {
        if(e.target !== clearBtn && !clearBtn.contains(e.target)) {
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length > 0) {
            const file = files[0];
            if (file.type.startsWith('image/')) {
                currentFile = file;
                const reader = new FileReader();
                reader.onload = (e) => {
                    imagePreview.src = e.target.result;
                    previewContainer.classList.remove('hidden');
                    analyzeBtn.classList.add('active');
                    analyzeBtn.disabled = false;
                    
                    // Reset result section
                    resultSection.classList.add('hidden');
                    analyzeBtn.innerHTML = 'Analyze Photo';
                }
                reader.readAsDataURL(file);
            }
        }
    }

    clearBtn.addEventListener('click', (e) => {
        e.stopPropagation(); // Prevent triggering the dropzone click
        currentFile = null;
        fileInput.value = '';
        imagePreview.src = '';
        previewContainer.classList.add('hidden');
        analyzeBtn.classList.remove('active');
        analyzeBtn.disabled = true;
        resultSection.classList.add('hidden');
    });

    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // Loading state
        analyzeBtn.innerHTML = '<span class="loading"></span> Analyzing...';
        analyzeBtn.disabled = true;
        resultSection.classList.add('hidden');

        const formData = new FormData();
        formData.append('image', currentFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (data.success) {
                displayResult(data.screen_prob, data.is_screen);
            } else {
                alert('Error: ' + data.error);
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the server.');
        } finally {
            analyzeBtn.innerHTML = 'Analyze Photo';
            analyzeBtn.disabled = false;
        }
    });

    function displayResult(screenProb, isScreen) {
        resultSection.classList.remove('hidden');
        
        // Format as percentage
        const screenPercent = (screenProb * 100).toFixed(1);
        const realPercent = ((1 - screenProb) * 100).toFixed(1);
        
        const confidence = isScreen ? screenPercent : realPercent;
        
        // Update Title and Colors
        if (isScreen) {
            resultTitle.innerHTML = `<span style="color: var(--danger)">It's a Screen Photo!</span>`;
            meterFill.style.background = 'var(--danger)';
        } else {
            resultTitle.innerHTML = `<span style="color: var(--success)">It's a Real Photo!</span>`;
            meterFill.style.background = 'var(--success)';
        }
        
        // Animate the bar (0% is left/real, 100% is right/screen)
        setTimeout(() => {
            meterFill.style.width = `${screenPercent}%`;
        }, 100); // small delay to allow CSS transition to catch

        confidenceVal.innerText = `${confidence}%`;
    }
});
