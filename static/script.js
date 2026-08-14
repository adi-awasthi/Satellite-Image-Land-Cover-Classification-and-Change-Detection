// Switch display of sections and active buttons
function switchTab(tabName) {
    document.getElementById('section-analysis').classList.toggle('active', tabName === 'analysis');
    document.getElementById('section-change').classList.toggle('active', tabName === 'change');
    document.getElementById('btn-tab-analysis').classList.toggle('active', tabName === 'analysis');
    document.getElementById('btn-tab-change').classList.toggle('active', tabName === 'change');
}

// Preview client-side image files immediately upon selection
function previewImage(input, previewId) {
    const file = input.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = e => document.getElementById(previewId).src = e.target.result;
        reader.readAsDataURL(file);
    }
}

// Standard helper to handle loading transitions on form submissions
function handleFormSubmit(formId, btnId, loadingId) {
    const form = document.getElementById(formId);
    if (form) {
        form.addEventListener('submit', () => {
            const btn = document.getElementById(btnId);
            btn.disabled = true;
            btn.innerText = 'Processing...';
            document.getElementById(loadingId).style.display = 'block';
        });
    }
}

// Bind load event transitions
handleFormSubmit('form-analysis', 'btn-analysis', 'loading-analysis');
handleFormSubmit('form-change', 'btn-change', 'loading-change');
