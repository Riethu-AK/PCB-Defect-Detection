document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const browseBtn = document.getElementById('browseBtn');
    const uploadPlaceholder = document.getElementById('uploadPlaceholder');
    const imagePreviewContainer = document.getElementById('imagePreviewContainer');
    const imagePreview = document.getElementById('imagePreview');
    const removeImgBtn = document.getElementById('removeImgBtn');
    const detectBtn = document.getElementById('detectBtn');
    const btnLoader = document.getElementById('btnLoader');
    const btnText = document.querySelector('.btn-text');
    
    const emptyState = document.getElementById('emptyState');
    const resultsContent = document.getElementById('resultsContent');
    const resultImage = document.getElementById('resultImage');
    const downloadBtn = document.getElementById('downloadBtn');
    const modelUsedVal = document.getElementById('modelUsedVal');
    const totalDefectsVal = document.getElementById('totalDefectsVal');
    const inferenceTimeVal = document.getElementById('inferenceTimeVal');
    const resultsTableBody = document.getElementById('resultsTableBody');
    
    const modelSelect = document.getElementById('modelSelect');
    
    const errorToast = document.getElementById('errorToast');
    const toastMsg = document.getElementById('toastMsg');
    const toastClose = document.getElementById('toastClose');

    let currentFile = null;

    // --- Drag and Drop Logic ---
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        uploadArea.addEventListener(eventName, () => uploadArea.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        uploadArea.addEventListener(eventName, () => uploadArea.classList.remove('dragover'), false);
    });

    uploadArea.addEventListener('drop', (e) => {
        let dt = e.dataTransfer;
        let files = dt.files;
        handleFiles(files);
    }, false);

    // --- File Input Logic ---
    browseBtn.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length === 0) return;
        const file = files[0];
        
        // Validate file type
        const validTypes = ['image/jpeg', 'image/jpg', 'image/png'];
        if (!validTypes.includes(file.type)) {
            showError("Invalid file type. Please upload a JPG or PNG image.");
            return;
        }

        currentFile = file;
        
        // Show Preview
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            uploadPlaceholder.classList.add('hidden');
            imagePreviewContainer.classList.remove('hidden');
            detectBtn.disabled = false;
            
            // Reset Results
            resetResults();
        };
        reader.readAsDataURL(file);
    }

    // --- Remove Image ---
    removeImgBtn.addEventListener('click', () => {
        currentFile = null;
        fileInput.value = "";
        imagePreview.src = "";
        imagePreviewContainer.classList.add('hidden');
        uploadPlaceholder.classList.remove('hidden');
        detectBtn.disabled = true;
        resetResults();
    });

    function resetResults() {
        emptyState.classList.remove('hidden');
        resultsContent.classList.add('hidden');
        resultsTableBody.innerHTML = '';
        modelUsedVal.textContent = '-';
        totalDefectsVal.textContent = '0';
        inferenceTimeVal.textContent = '0 ms';
    }

    // --- Detection API Call ---
    detectBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // UI Loading State
        detectBtn.disabled = true;
        btnText.textContent = "Detecting...";
        btnLoader.classList.remove('hidden');
        
        const formData = new FormData();
        formData.append('file', currentFile);
        formData.append('model_type', modelSelect.value);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || "Failed to process image.");
            }

            // Populate Results
            resultImage.src = data.output_image_url;
            downloadBtn.href = data.output_image_url;
            
            // Set model name explicitly based on what was chosen
            modelUsedVal.textContent = modelSelect.options[modelSelect.selectedIndex].text;
            
            totalDefectsVal.textContent = data.total_defects;
            inferenceTimeVal.textContent = data.inference_time;

            resultsTableBody.innerHTML = '';
            
            if (data.detections.length === 0) {
                const tr = document.createElement('tr');
                tr.innerHTML = `<td colspan="3" style="text-align: center; color: var(--text-muted);">No defects detected. PCB is clean.</td>`;
                resultsTableBody.appendChild(tr);
            } else {
                data.detections.forEach(det => {
                    const tr = document.createElement('tr');
                    
                    let colorCode = '#3b82f6'; // default blue
                    if (det.class === 'short' || det.class === 'open') colorCode = '#ef4444'; // red for critical
                    else if (det.class === 'mousebite' || det.class === 'spur') colorCode = '#f59e0b'; // amber
                    
                    tr.innerHTML = `
                        <td style="font-weight: 500; color: ${colorCode}; text-transform: capitalize;">${det.class}</td>
                        <td>${det.confidence}%</td>
                        <td style="font-family: monospace;">${det.bbox}</td>
                    `;
                    resultsTableBody.appendChild(tr);
                });
            }

            // Show results panel
            emptyState.classList.add('hidden');
            resultsContent.classList.remove('hidden');

        } catch (error) {
            showError(error.message);
        } finally {
            // Revert UI Loading State
            detectBtn.disabled = false;
            btnText.textContent = "Detect Defects";
            btnLoader.classList.add('hidden');
        }
    });

    // --- Error Toast ---
    function showError(message) {
        toastMsg.textContent = message;
        errorToast.classList.remove('hidden');
        setTimeout(() => {
            errorToast.classList.add('hidden');
        }, 5000);
    }

    toastClose.addEventListener('click', () => {
        errorToast.classList.add('hidden');
    });
});
