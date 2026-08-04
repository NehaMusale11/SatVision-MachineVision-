/**
 * SatVision — Remote Sensing Image Classification
 * Frontend interactivity: drag-and-drop, predictions, animations
 */

document.addEventListener('DOMContentLoaded', () => {
    // ---- DOM Elements ----
    const uploadZone = document.getElementById('upload-zone');
    const uploadContent = document.getElementById('upload-content');
    const uploadPreview = document.getElementById('upload-preview');
    const previewImage = document.getElementById('preview-image');
    const clearPreview = document.getElementById('clear-preview');
    const fileInput = document.getElementById('file-input');
    const classifyBtn = document.getElementById('classify-btn');
    const btnText = classifyBtn.querySelector('.btn-text');
    const btnLoader = classifyBtn.querySelector('.btn-loader');
    const resultsSection = document.getElementById('results-section');

    let selectedFile = null;

    // ---- SVG Gradient for confidence ring (add to DOM) ----
    const svgNS = 'http://www.w3.org/2000/svg';
    const defsEl = document.createElementNS(svgNS, 'defs');
    const gradEl = document.createElementNS(svgNS, 'linearGradient');
    gradEl.setAttribute('id', 'ring-gradient');
    gradEl.setAttribute('x1', '0%');
    gradEl.setAttribute('y1', '0%');
    gradEl.setAttribute('x2', '100%');
    gradEl.setAttribute('y2', '100%');
    
    const stop1 = document.createElementNS(svgNS, 'stop');
    stop1.setAttribute('offset', '0%');
    stop1.setAttribute('stop-color', '#00e5ff');
    const stop2 = document.createElementNS(svgNS, 'stop');
    stop2.setAttribute('offset', '100%');
    stop2.setAttribute('stop-color', '#b388ff');
    
    gradEl.appendChild(stop1);
    gradEl.appendChild(stop2);
    defsEl.appendChild(gradEl);
    
    const ringSvg = document.querySelector('.confidence-ring svg');
    if (ringSvg) {
        ringSvg.prepend(defsEl);
    }

    // ---- Upload Zone Events ----
    uploadZone.addEventListener('click', (e) => {
        if (e.target !== clearPreview && !clearPreview.contains(e.target)) {
            fileInput.click();
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Drag & Drop
    ['dragenter', 'dragover'].forEach(event => {
        uploadZone.addEventListener(event, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.add('drag-over');
        });
    });

    ['dragleave', 'drop'].forEach(event => {
        uploadZone.addEventListener(event, (e) => {
            e.preventDefault();
            e.stopPropagation();
            uploadZone.classList.remove('drag-over');
        });
    });

    uploadZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    // ---- Sample Chip Clicks ----
    document.querySelectorAll('.sample-chip').forEach(chip => {
        chip.addEventListener('click', async () => {
            const sampleName = chip.getAttribute('data-sample');
            if (!sampleName) return;

            // Highlight active chip
            document.querySelectorAll('.sample-chip').forEach(c => c.classList.remove('active'));
            chip.classList.add('active');

            // Show preview image in upload box
            const sampleImgSrc = chip.querySelector('img').src;
            previewImage.src = sampleImgSrc;
            uploadContent.style.display = 'none';
            uploadPreview.style.display = 'flex';
            classifyBtn.disabled = false;

            // Set loading and fetch sample prediction
            setLoading(true);

            try {
                const response = await fetch(`/predict_sample/${sampleName}`, {
                    method: 'POST'
                });

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(data.error || 'Sample prediction failed');
                }

                if (data.success) {
                    displayResults(data);
                } else {
                    throw new Error(data.error || 'Unknown error');
                }
            } catch (error) {
                showError(error.message);
            } finally {
                setLoading(false);
            }
        });
    });

    // Clear preview
    clearPreview.addEventListener('click', (e) => {
        e.stopPropagation();
        document.querySelectorAll('.sample-chip').forEach(c => c.classList.remove('active'));
        clearFile();
    });


    // ---- File Handling ----
    function handleFile(file) {
        // Validate file type
        const validTypes = ['image/png', 'image/jpeg', 'image/tiff', 'image/bmp', 'image/webp'];
        if (!validTypes.includes(file.type) && !file.name.match(/\.(png|jpg|jpeg|tif|tiff|bmp|webp)$/i)) {
            showError('Please upload a valid image file (PNG, JPG, TIFF, BMP, or WebP)');
            return;
        }

        // Validate file size (16MB max)
        if (file.size > 16 * 1024 * 1024) {
            showError('File size must be under 16MB');
            return;
        }

        selectedFile = file;

        // Show preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            uploadContent.style.display = 'none';
            uploadPreview.style.display = 'flex';
            uploadPreview.style.animation = 'fadeIn 0.3s ease-out';
            classifyBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    function clearFile() {
        selectedFile = null;
        fileInput.value = '';
        previewImage.src = '';
        uploadContent.style.display = 'flex';
        uploadPreview.style.display = 'none';
        classifyBtn.disabled = true;
    }

    // ---- Classification ----
    classifyBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // Show loading state
        setLoading(true);

        try {
            const formData = new FormData();
            formData.append('file', selectedFile);

            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Prediction failed');
            }

            if (data.success) {
                displayResults(data);
            } else {
                throw new Error(data.error || 'Unknown error');
            }
        } catch (error) {
            showError(error.message);
        } finally {
            setLoading(false);
        }
    });

    function setLoading(loading) {
        if (loading) {
            btnText.style.display = 'none';
            btnLoader.style.display = 'flex';
            classifyBtn.disabled = true;
        } else {
            btnText.style.display = 'inline';
            btnLoader.style.display = 'none';
            classifyBtn.disabled = false;
        }
    }

    // ---- Display Results ----
    function displayResults(data) {
        // Show results section with animation
        resultsSection.style.display = 'block';
        resultsSection.style.animation = 'fadeInUp 0.6s ease-out';
        
        // Scroll to results
        setTimeout(() => {
            resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 100);

        // Update subtitle
        const subtitle = document.getElementById('results-subtitle');
        subtitle.textContent = `Classified as ${data.top_class} with ${(data.top_confidence * 100).toFixed(1)}% confidence`;

        // Top prediction
        document.getElementById('top-pred-icon').textContent = data.top_icon;
        document.getElementById('top-pred-class').textContent = data.top_class;
        document.getElementById('top-pred-desc').textContent = data.top_description;

        // Confidence ring animation
        const ringFill = document.getElementById('ring-fill');
        const ringValue = document.getElementById('ring-value');
        const circumference = 2 * Math.PI * 54; // r=54
        const offset = circumference * (1 - data.top_confidence);
        
        setTimeout(() => {
            ringFill.style.strokeDashoffset = offset;
        }, 200);

        // Animated counter for ring value
        animateCounter(ringValue, 0, data.top_confidence * 100, 1500, (val) => `${val.toFixed(1)}%`);

        // Original and Grad-CAM images
        document.getElementById('result-original').src = `data:image/png;base64,${data.original_image}`;
        document.getElementById('result-gradcam').src = `data:image/png;base64,${data.gradcam_image}`;

        // All predictions list
        const predList = document.getElementById('predictions-list');
        predList.innerHTML = '';

        data.predictions.forEach((pred, index) => {
            const item = document.createElement('div');
            item.className = `prediction-item${index === 0 ? ' top-item' : ''}`;
            
            item.innerHTML = `
                <span class="pred-icon">${pred.icon}</span>
                <div class="pred-info">
                    <span class="pred-name">${pred.class}</span>
                    <div class="pred-bar-container">
                        <div class="pred-bar" data-width="${pred.confidence * 100}"></div>
                    </div>
                </div>
                <span class="pred-value">${pred.percentage}</span>
            `;

            predList.appendChild(item);

            // Animate bar with staggered delay
            setTimeout(() => {
                const bar = item.querySelector('.pred-bar');
                bar.style.width = `${pred.confidence * 100}%`;
                
                // Color gradient based on confidence
                if (pred.confidence > 0.5) {
                    bar.style.background = 'linear-gradient(90deg, #00e5ff, #1de9b6)';
                } else if (pred.confidence > 0.1) {
                    bar.style.background = 'linear-gradient(90deg, #448aff, #00e5ff)';
                } else {
                    bar.style.background = 'linear-gradient(90deg, #b388ff, #448aff)';
                }
            }, 300 + index * 100);
        });
    }

    // ---- Animated Counter ----
    function animateCounter(element, start, end, duration, formatter) {
        const startTime = performance.now();
        
        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            
            // Ease out cubic
            const eased = 1 - Math.pow(1 - progress, 3);
            const value = start + (end - start) * eased;
            
            element.textContent = formatter(value);
            
            if (progress < 1) {
                requestAnimationFrame(update);
            }
        }
        
        requestAnimationFrame(update);
    }

    // ---- Error Display ----
    function showError(message) {
        // Create toast notification
        const toast = document.createElement('div');
        toast.style.cssText = `
            position: fixed;
            bottom: 32px;
            right: 32px;
            padding: 16px 24px;
            background: rgba(255, 64, 129, 0.95);
            color: white;
            border-radius: 12px;
            font-size: 0.9rem;
            font-weight: 500;
            box-shadow: 0 8px 32px rgba(255, 64, 129, 0.3);
            z-index: 10000;
            animation: fadeInUp 0.3s ease-out;
            max-width: 400px;
        `;
        toast.textContent = `⚠️ ${message}`;
        document.body.appendChild(toast);

        setTimeout(() => {
            toast.style.animation = 'fadeIn 0.3s ease-out reverse';
            setTimeout(() => toast.remove(), 300);
        }, 5000);
    }

    // ---- Navbar Scroll Effect ----
    const navbar = document.getElementById('navbar');
    let lastScroll = 0;

    window.addEventListener('scroll', () => {
        const currentScroll = window.scrollY;
        
        if (currentScroll > 100) {
            navbar.style.background = 'rgba(5, 6, 15, 0.92)';
            navbar.style.boxShadow = '0 4px 24px rgba(0, 0, 0, 0.3)';
        } else {
            navbar.style.background = 'rgba(5, 6, 15, 0.75)';
            navbar.style.boxShadow = 'none';
        }
        
        lastScroll = currentScroll;
    });

    // ---- Smooth Scroll for Nav Links ----
    document.querySelectorAll('.nav-link').forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            const target = document.querySelector(link.getAttribute('href'));
            if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        });
    });

    // ---- Intersection Observer for Animations ----
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('visible');
            }
        });
    }, observerOptions);

    // Animate class cards and about cards on scroll
    document.querySelectorAll('.class-card, .about-card').forEach((card, index) => {
        card.classList.add('animate-on-scroll');
        card.style.transitionDelay = `${index * 0.05}s`;
        observer.observe(card);
    });
});
