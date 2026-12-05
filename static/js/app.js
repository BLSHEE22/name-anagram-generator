// Configuration for items per page (rows displayed)
// Change this value to adjust how many anagrams are shown per page
// Valid values: any number >= 1
const ITEMS_PER_PAGE = 7;

class AnagramApp {
    constructor() {
        this.currentName = '';
        this.allAnagrams = [];
        this.selectedAnagrams = [];
        this.rankedAnagrams = [];
        this.keptAnagrams = new Set();
        this.draggedItem = null;
        this.searchStopped = false;
        this.searchComplete = false;
        this.progressByLength = {};
        this.currentPage = 1;
        this.itemsPerPage = ITEMS_PER_PAGE;
        this.totalPages = 1;
        this.roundAnagramIndices = [];
        this.roundTransitioning = false;
        
        // Voting pagination
        this.votingCurrentPage = 1;
        this.votingTotalPages = 1;

        this.initializeElements();
        this.attachEventListeners();
    }

    initializeElements() {
        // Theme toggle
        this.themeToggle = document.getElementById('themeToggle');

        // Input screen
        this.nameInput = document.getElementById('nameInput');
        this.submitBtn = document.getElementById('submitBtn');
        this.inputError = document.getElementById('inputError');

        // Screen references
        this.inputScreen = document.getElementById('inputScreen');
        this.loadingScreen = document.getElementById('loadingScreen');
        this.anagramListScreen = document.getElementById('anagramListScreen');
        this.votingScreen = document.getElementById('votingScreen');
        this.resultScreen = document.getElementById('resultScreen');
        this.noResultsScreen = document.getElementById('noResultsScreen');
        this.noResultsMessage = document.getElementById('noResultsMessage');

        // Loading/Progress screen elements
        this.statusIndicator = document.getElementById('statusIndicator');
        this.statusText = document.getElementById('statusText');
        this.totalCount = document.getElementById('totalCount');
        this.progressChart = document.getElementById('progressChart');
        this.stopSearchBtn = document.getElementById('stopSearchBtn');
        this.loadingScreenTitle = document.getElementById('loadingScreenTitle');

        // Anagram list screen
        this.anagramsList = document.getElementById('anagramsList');
        this.anagramCount = document.getElementById('anagramCount');
        this.finishSelectingBtn = document.getElementById('finishSelectingBtn');
        this.anagramListTitle = document.querySelector('#anagramListScreen .list-header h2');
        this.paginationControls = document.getElementById('paginationControls');
        this.prevPageBtn = document.getElementById('prevPageBtn');
        this.pageInfo = document.getElementById('pageInfo');

        // Voting screen
        this.votingTitle = document.getElementById('votingTitle');
        this.votingList = document.getElementById('votingList');
        this.confirmWinnerBtn = document.getElementById('confirmWinnerBtn');
        this.backVotingBtn = document.getElementById('backVotingBtn');
        this.votingPaginationControls = document.getElementById('votingPaginationControls');
        this.votingPrevPageBtn = document.getElementById('votingPrevPageBtn');
        this.votingNextPageBtn = document.getElementById('votingNextPageBtn');
        this.votingPageInfo = document.getElementById('votingPageInfo');

        // Result screen
        this.resultTitle = document.getElementById('resultTitle');
        this.rankedResultList = document.getElementById('rankedResultList');
        this.originalName = document.getElementById('originalName');
        this.restartBtn = document.getElementById('restartBtn');

        // Toast
        this.toast = document.getElementById('toast');

        this.initializeTheme();
    }

    attachEventListeners() {
        this.submitBtn.addEventListener('click', () => this.handleInputSubmit());
        this.nameInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') this.handleInputSubmit();
        });

        this.stopSearchBtn.addEventListener('click', () => this.stopSearch());
        document.getElementById('retrySearchBtn').addEventListener('click', () => this.retrySearch());
        document.getElementById('newNameBtn').addEventListener('click', () => this.startNewName());
        this.themeToggle.addEventListener('click', () => this.toggleTheme());

        this.finishSelectingBtn.addEventListener('click', () => {
            this.proceedToRanking();
        });
        this.confirmWinnerBtn.addEventListener('click', () => this.showResult());
        this.backVotingBtn.addEventListener('click', () => this.showAnagramListScreen());
        this.restartBtn.addEventListener('click', () => this.restart());
        
        this.prevPageBtn.addEventListener('click', () => this.previousPage());
        
        this.votingPrevPageBtn.addEventListener('click', () => this.votingPreviousPage());
        this.votingNextPageBtn.addEventListener('click', () => this.votingNextPage());
    }

    showScreen(screenName) {
        document.querySelectorAll('.screen').forEach((screen) => {
            screen.classList.remove('active');
        });
        screenName.classList.add('active');
    }

    capitalizeWords(str) {
        // Return the string as-is to preserve original casing
        return str;
    }

    async handleInputSubmit() {
        const name = this.nameInput.value.trim();

        if (!name) {
            this.showError('Please enter a name');
            return;
        }

        this.currentName = name;
        this.searchStopped = false;
        this.selectedAnagrams = [];
        this.allAnagrams = [];
        this.keptAnagrams.clear();
        this.inputError.style.display = 'none';
        
        // Reset loading screen UI to clear stale data
        this.totalCount.textContent = '0';
        this.progressChart.innerHTML = '';
        this.statusText.textContent = 'Search in progress...';
        this.statusIndicator.classList.remove('complete');
        this.statusIndicator.classList.add('active');
        this.stopSearchBtn.style.display = 'block';
        this.loadingScreenTitle.textContent = this.capitalizeWords(name);

        this.showScreen(this.loadingScreen);

        try {
            await this.streamAnagrams(name);
        } catch (error) {
            console.error('Error:', error);
            this.showError('An error occurred. Please try again.');
            this.showScreen(this.inputScreen);
        }
    }

    async streamAnagrams(name) {
        try {
            const response = await fetch('/api/generate-anagrams-stream', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name }),
            });

            if (!response.ok) {
                const data = await response.json();
                this.showError(data.error || 'Error generating anagrams');
                this.showScreen(this.inputScreen);
                return;
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            let hasAnagrams = false;
            this.searchComplete = false;
            this.progressByLength = {};

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                
                // Check if user stopped the search
                if (this.searchStopped) {
                    reader.cancel();
                    break;
                }

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split('\n');
                buffer = lines.pop(); // Keep incomplete line in buffer

                for (const line of lines) {
                    if (line.startsWith('data: ')) {
                        try {
                            const message = JSON.parse(line.slice(6));
                            
                            if (message.type === 'start') {
                                // Starting the stream - show loading screen
                                this.showScreen(this.loadingScreen);
                                this.searchStopped = false;
                                this.allAnagrams = [];
                                this.keptAnagrams.clear();
                                this.progressByLength = {};
                                // Reset UI elements to clear stale data
                                this.totalCount.textContent = '0';
                                this.progressChart.innerHTML = '';
                                this.statusText.textContent = 'Search in progress...';
                                this.statusIndicator.classList.remove('complete');
                                this.statusIndicator.classList.add('active');
                            } else if (message.type === 'search_length') {
                                // Update when the search moves to a new word length
                                this.statusText.textContent = `Searching for ${message.current_length}-letter words...`;
                            } else if (message.type === 'progress') {
                                // Progress update with count by length
                                this.totalCount.textContent = message.total;
                                this.progressByLength = message.by_length;
                                
                                this.updateProgressDisplay();
                            } else if (message.type === 'anagram') {
                                // New anagram found (before scoring)
                                this.allAnagrams.push({ anagram: message.anagram, score: 0 });
                                hasAnagrams = true;
                            } else if (message.type === 'scored') {
                                // Anagram with score
                                const index = this.allAnagrams.findIndex(a => a.anagram === message.anagram);
                                if (index !== -1) {
                                    this.allAnagrams[index].score = message.score;
                                } else {
                                    this.allAnagrams.push({ anagram: message.anagram, score: message.score });
                                }
                                this.renderAnagramList();
                            } else if (message.type === 'complete') {
                                // Streaming complete - auto-advance to anagram list
                                this.searchComplete = true;
                                this.statusIndicator.classList.remove('active');
                                this.statusIndicator.classList.add('complete');
                                this.statusText.textContent = 'Search complete!';
                                this.stopSearchBtn.style.display = 'none';
                                
                                if (!hasAnagrams) {
                                    this.showNoAnagramsScreen(false);
                                } else {
                                    // Auto-advance to anagram list screen
                                    setTimeout(() => {
                                        this.proceedWithAnagrams();
                                    }, 500);
                                }
                            }
                        } catch (e) {
                            console.error('Error parsing message:', e);
                        }
                    }
                }
            }
            
            // If search was stopped manually, proceed with collected anagrams
            if (this.searchStopped && hasAnagrams) {
                this.proceedWithAnagrams();
            }
        } catch (error) {
            console.error('Stream error:', error);
            throw error;
        }
    }

    updateProgressDisplay() {
        // Sort by longest word length (descending)
        const sortedLengths = Object.keys(this.progressByLength)
            .map(Number)
            .sort((a, b) => b - a);
        
        // Clear the chart
        this.progressChart.innerHTML = '';
        
        if (sortedLengths.length === 0) {
            return;
        }
        
        // Always use single column layout - no split view
        const numLengths = sortedLengths.length;
        
        // Chart dimensions - single column only
        const baseChartWidth = 400;
        const baseChartHeight = 180;
        const chartWidth = baseChartWidth;
        const chartHeight = baseChartHeight;
        
        const margin = { top: 25, right: 15, bottom: 50, left: 35 };
        const plotWidth = chartWidth - margin.left - margin.right;
        const plotHeight = chartHeight - margin.top - margin.bottom;
        
        // Calculate max count for scaling
        const maxCount = Math.max(...sortedLengths.map(len => this.progressByLength[len]));
        
        const barWidth = plotWidth / numLengths;
        const padding = barWidth * 0.15;
        const actualBarWidth = barWidth - padding;
        
        // Update viewBox for dynamic chart dimensions
        this.progressChart.setAttribute('viewBox', `0 0 ${chartWidth} ${chartHeight}`);
        
        // Add background
        const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        bg.setAttribute('width', chartWidth);
        bg.setAttribute('height', chartHeight);
        bg.setAttribute('fill', 'rgba(0,0,0,0.02)');
        this.progressChart.appendChild(bg);
        
        // Get theme colors
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        const barColor = '#22c55e';
        const textColor = isDark ? '#ffffff' : '#1a1a1a';
        const secondaryColor = isDark ? '#888888' : '#666666';
        
        // Add Y-axis line
        const yAxis = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        yAxis.setAttribute('x1', margin.left);
        yAxis.setAttribute('y1', margin.top);
        yAxis.setAttribute('x2', margin.left);
        yAxis.setAttribute('y2', margin.top + plotHeight);
        yAxis.setAttribute('stroke', 'var(--text-secondary)');
        yAxis.setAttribute('stroke-width', '2');
        this.progressChart.appendChild(yAxis);
        
        // Add X-axis line
        const xAxis = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        xAxis.setAttribute('x1', margin.left);
        xAxis.setAttribute('y1', margin.top + plotHeight);
        xAxis.setAttribute('x2', margin.left + plotWidth);
        xAxis.setAttribute('y2', margin.top + plotHeight);
        xAxis.setAttribute('stroke', 'var(--text-secondary)');
        xAxis.setAttribute('stroke-width', '2');
        this.progressChart.appendChild(xAxis);
        
        // Draw bars
        sortedLengths.forEach((length, index) => {
            const count = this.progressByLength[length];
            const barHeight = (count / maxCount) * plotHeight;
            const x = margin.left + (index * barWidth) + (padding / 2);
            const y = margin.top + plotHeight - barHeight;
            
            // Alternate between red and green (Christmas style)
            const barChristmasColor = index % 2 === 0 ? '#dc2626' : '#16a34a';
            
            // Draw bar
            const bar = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
            bar.setAttribute('x', x);
            bar.setAttribute('y', y);
            bar.setAttribute('width', actualBarWidth);
            bar.setAttribute('height', barHeight);
            bar.setAttribute('fill', barChristmasColor);
            bar.setAttribute('opacity', '0.85');
            bar.setAttribute('class', 'chart-bar');
            this.progressChart.appendChild(bar);
            
            // Add count label on top of bar - positioned with enough space
            const countLabel = document.createElementNS('http://www.w3.org/2000/svg', 'text');
            countLabel.setAttribute('x', x + actualBarWidth / 2);
            countLabel.setAttribute('y', Math.max(y - 5, 10)); // Ensure it's always at least 10px from top
            countLabel.setAttribute('text-anchor', 'middle');
            countLabel.setAttribute('fill', textColor);
            countLabel.setAttribute('font-size', '10');
            countLabel.setAttribute('font-weight', '600');
            countLabel.setAttribute('dominant-baseline', 'middle');
            countLabel.textContent = count;
            this.progressChart.appendChild(countLabel);
            
            // Add X-axis label (letter length) - positioned lower to avoid clash
            const xLabel = document.createElementNS('http://www.w3.org/2000/svg', 'text');
            xLabel.setAttribute('x', x + actualBarWidth / 2);
            xLabel.setAttribute('y', margin.top + plotHeight + 18);
            xLabel.setAttribute('text-anchor', 'middle');
            xLabel.setAttribute('fill', textColor);
            xLabel.setAttribute('font-size', '10');
            xLabel.textContent = length;
            this.progressChart.appendChild(xLabel);
        });
        
        // Add Y-axis label
        const yAxisLabel = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        yAxisLabel.setAttribute('x', 12);
        yAxisLabel.setAttribute('y', margin.top + plotHeight / 2);
        yAxisLabel.setAttribute('text-anchor', 'middle');
        yAxisLabel.setAttribute('fill', secondaryColor);
        yAxisLabel.setAttribute('font-size', '9');
        yAxisLabel.setAttribute('transform', `rotate(-90, 12, ${margin.top + plotHeight / 2})`);
        yAxisLabel.textContent = 'Count';
        this.progressChart.appendChild(yAxisLabel);
        
        // Add X-axis label - positioned at very bottom with more space
        const xAxisLabel = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        xAxisLabel.setAttribute('x', margin.left + plotWidth / 2);
        xAxisLabel.setAttribute('y', chartHeight - 2);
        xAxisLabel.setAttribute('text-anchor', 'middle');
        xAxisLabel.setAttribute('fill', secondaryColor);
        xAxisLabel.setAttribute('font-size', '9');
        xAxisLabel.textContent = 'Longest Word Length (Letters)';
        this.progressChart.appendChild(xAxisLabel);
    }

    stopSearch() {
        this.searchStopped = true;
        this.statusIndicator.classList.remove('active');
        this.statusIndicator.classList.add('complete');
        this.statusText.textContent = 'Search stopped. Proceeding...';
        this.stopSearchBtn.style.display = 'none';
        
        // Auto-advance to anagrams screen if any were found
        if (this.allAnagrams.length > 0) {
            setTimeout(() => {
                this.proceedWithAnagrams();
            }, 500);
        } else {
            this.statusIndicator.classList.remove('complete');
            this.showNoAnagramsScreen(true);
        }
    }

    showNoAnagramsScreen(wasStopped) {
        this.noResultsMessage.textContent = wasStopped
            ? 'The search was stopped before any anagrams were found.'
            : 'The search ran out of time before any anagrams were found.';
        this.showScreen(this.noResultsScreen);
    }

    retrySearch() {
        this.nameInput.value = this.currentName;
        this.handleInputSubmit();
    }

    startNewName() {
        this.nameInput.value = '';
        this.inputError.style.display = 'none';
        this.showScreen(this.inputScreen);
        this.nameInput.focus();
    }

    proceedWithAnagrams() {
        // Transition from loading to anagram list
        if (this.allAnagrams.length === 0) {
            this.showNoAnagramsScreen(this.searchStopped);
            return;
        }
        
        // Check if anagrams need scoring (search was stopped early)
        const needsScoring = this.allAnagrams.some(item => !item.score || item.score === 0);
        
        if (needsScoring) {
            // Calculate scores before showing the keep/delete screen
            this.calculateAndProceedWithAnagrams();
        } else {
            this.showAnagramListScreen();
        }
    }

    async calculateAndProceedWithAnagrams() {
        try {
            // Update loading screen to show scoring in progress
            this.statusText.textContent = 'Calculating scores...';
            this.statusIndicator.classList.add('active');
            this.statusIndicator.classList.remove('complete');
            this.showScreen(this.loadingScreen);

            // Extract anagram texts for scoring
            const anagrams = this.allAnagrams.map(item => 
                typeof item === 'object' ? item.anagram : item
            );
            
            const response = await fetch('/api/rank-anagrams', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: this.currentName,
                    anagrams: anagrams.map(a => ({ anagram: a })),
                }),
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Error calculating scores');
            }

            // Update allAnagrams with the scored versions
            if (data.ranked) {
                data.ranked.forEach(rankedItem => {
                    const index = this.allAnagrams.findIndex(a => a.anagram === rankedItem.anagram);
                    if (index !== -1) {
                        this.allAnagrams[index].score = rankedItem.score;
                    }
                });
            }

            // Now show the anagram list with scores
            this.showAnagramListScreen();
        } catch (error) {
            console.error('Error calculating scores:', error);
            this.showError('Error calculating scores. Please try again.');
            this.showScreen(this.inputScreen);
        }
    }

    showAnagramListScreen() {
        this.anagramsList.innerHTML = '';
        this.keptAnagrams.clear();
        this.roundAnagramIndices = this.allAnagrams
            .map((item, index) => ({ item, index, score: typeof item === 'object' ? item.score : 0 }))
            .filter(({ item }) => !item.deleted)
            .sort((a, b) => b.score - a.score)
            .map(({ index }) => index);
        this.anagramListTitle.textContent = this.capitalizeWords(this.currentName);
        this.renderAnagramList();
        this.showScreen(this.anagramListScreen);
    }

    renderAnagramList() {
        this.anagramsList.innerHTML = '';
        
        // Filter out deleted items
        const activeItems = this.allAnagrams.filter(item => !item.deleted);
        
        // Determine if we should use multi-column layout
        const useMultiColumn = activeItems.length > window.MAX_SINGLE_COLUMN_ITEMS;
        console.log(`renderAnagramList: ${activeItems.length} items, threshold: ${window.MAX_SINGLE_COLUMN_ITEMS}, useMultiColumn: ${useMultiColumn}`);
        
        this.anagramsList.classList.remove('multi-column', 'single-column');
        this.anagramsList.classList.add(useMultiColumn ? 'multi-column' : 'single-column');
        
        // Find max score for gradient calculation
        const maxScore = Math.max(...activeItems.map(a => typeof a === 'object' ? a.score : 0), 0);
        
        // Show all anagrams at once (no pagination)
        // Use roundAnagramIndices if available (from showAnagramListScreen), otherwise use all indices
        let indicesToRender;
        if (this.roundAnagramIndices && this.roundAnagramIndices.length > 0) {
            indicesToRender = this.roundAnagramIndices;
        } else {
            // During streaming or if roundAnagramIndices not set, render all anagrams sorted by score
            indicesToRender = this.allAnagrams
                .map((item, index) => ({ item, index, score: typeof item === 'object' ? item.score : 0 }))
                .filter(({ item }) => !item.deleted)
                .sort((a, b) => b.score - a.score)
                .map(({ index }) => index);
        }
        
        const pageItems = indicesToRender
            .map(originalIndex => {
                const item = this.allAnagrams[originalIndex];
                return { originalIndex, item, score: typeof item === 'object' ? item.score : 0 };
            })
            .filter(({ item }) => !item.deleted);
        
        pageItems.forEach((itemData) => {
            const { originalIndex, item, score } = itemData;
            const anagramObj = typeof item === 'object' ? item : { anagram: item, score: 0 };
            const anagramText = anagramObj.anagram;
            
            const element = document.createElement('div');
            element.className = 'anagram-item';
            element.id = `anagram-${originalIndex}`;
            
            if (this.keptAnagrams.has(originalIndex)) {
                element.classList.add('kept');
            }
            
            // Calculate gradient color based on score (green to gold)
            const scorePercentage = maxScore > 0 ? score / maxScore : 0;
            const gradientColor = this.getGradientColor(scorePercentage);
            element.style.borderLeftColor = gradientColor;

            const textDiv = document.createElement('div');
            textDiv.className = 'anagram-text';
            
            const anagramSpan = document.createElement('span');
            anagramSpan.className = 'anagram-name';
            anagramSpan.textContent = anagramText;
            
            const scoreSpan = document.createElement('span');
            scoreSpan.className = 'anagram-score';
            scoreSpan.textContent = this.getScoreDisplay(score, anagramText);
            
            textDiv.appendChild(anagramSpan);
            textDiv.appendChild(scoreSpan);

            const actionsDiv = document.createElement('div');
            actionsDiv.className = 'anagram-actions';

            const keepBtn = document.createElement('button');
            keepBtn.className = 'btn-keep';
            keepBtn.textContent = this.keptAnagrams.has(originalIndex) ? '♥ Kept' : '♡ Keep';
            keepBtn.addEventListener('click', () => this.toggleKeep(originalIndex, element, keepBtn));

            const reorderBtn = document.createElement('button');
            reorderBtn.className = 'btn-reorder';
            reorderBtn.textContent = '🔀';
            reorderBtn.addEventListener('click', () => this.reorderAnagram(anagramSpan, originalIndex));

            actionsDiv.appendChild(keepBtn);
            actionsDiv.appendChild(reorderBtn);

            element.appendChild(textDiv);
            element.appendChild(actionsDiv);

            this.anagramsList.appendChild(element);
        });
        
        // Set the list to always have a fixed grid that accommodates 10 items
        this.anagramsList.style.minHeight = 'auto';
        
        this.updateAnagramCount();
        this.updatePaginationControls();
    }

    getGradientColor(percentage) {
        // Gradient from green (#165e3e) to gold (#d4af37)
        const startColor = { r: 22, g: 94, b: 62 };   // #165e3e (green)
        const endColor = { r: 212, g: 175, b: 55 };   // #d4af37 (gold)
        
        const r = Math.round(startColor.r + (endColor.r - startColor.r) * percentage);
        const g = Math.round(startColor.g + (endColor.g - startColor.g) * percentage);
        const b = Math.round(startColor.b + (endColor.b - startColor.b) * percentage);
        
        return `rgb(${r}, ${g}, ${b})`;
    }

    getLongestWordLength(anagramText) {
        // Find the longest word in the anagram
        const words = anagramText.split(' ');
        return Math.max(...words.map(w => w.length));
    }

    getScoreDisplay(score, anagramText) {
        // Always show the score on the Found Anagrams screen
        return `Score: ${score}`;
    }

    toggleKeep(index, element, button) {
        if (this.keptAnagrams.has(index)) {
            this.keptAnagrams.delete(index);
            button.textContent = '♡ Keep';
        } else {
            this.keptAnagrams.add(index);
            button.textContent = '♥ Kept';
        }
        this.renderAnagramList();
    }

    reorderAnagram(anagramSpan, index) {
        // Get the current anagram text
        const currentText = anagramSpan.textContent;
        
        // Split the anagram into words
        const words = currentText.split(' ').filter(word => word.length > 0);
        
        // If there's only one word, there's nothing to shuffle
        if (words.length <= 1) {
            return;
        }
        
        // Keep shuffling until we get a different arrangement
        let shuffledText = currentText;
        while (shuffledText === currentText) {
            // Create a copy to shuffle
            const wordsCopy = [...words];
            
            // Shuffle the words using Fisher-Yates algorithm
            for (let i = wordsCopy.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [wordsCopy[i], wordsCopy[j]] = [wordsCopy[j], wordsCopy[i]];
            }
            
            shuffledText = wordsCopy.join(' ');
        }
        
        // Update the displayed text
        anagramSpan.textContent = shuffledText;
        
        // Update the data model so the shuffled version persists through ranking and final rounds
        const filteredItems = this.allAnagrams.filter(item => !item.deleted);
        if (filteredItems[index]) {
            filteredItems[index].anagram = shuffledText;
        }
        
        // Add a brief animation to indicate the change
        anagramSpan.classList.add('reordered');
        setTimeout(() => {
            anagramSpan.classList.remove('reordered');
        }, 400);
    }

    toggleDelete(index, element) {
        // Add deleted animation class
        element.classList.add('deleted');
        
        // After animation completes, mark as truly deleted and re-render
        setTimeout(() => {
            const item = this.allAnagrams[index];
            const deletedItem = { ...item, deleted: true };
            this.allAnagrams[index] = deletedItem;
            
            // If it was kept, remove it from kept set
            this.keptAnagrams.delete(index);
            
            this.renderAnagramList();
        }, 400); // Match the animation duration
    }

    updateAnagramCount() {
        const keptCount = this.keptAnagrams.size;
        const deletedCount = this.allAnagrams.filter(item => item.deleted).length;
        const availableCount = this.allAnagrams.length - deletedCount;
        
        this.anagramCount.textContent = `${availableCount} anagrams available • ${keptCount} kept`;
        
        // Enable button only if there are kept or available anagrams
        this.finishSelectingBtn.disabled = availableCount === 0;
    }

    updatePaginationControls() {
        // Hide pagination controls for all-at-once view
        this.paginationControls.style.display = 'none';
        this.finishSelectingBtn.textContent = 'Continue to Voting';
    }

    previousPage() {
        // No longer used in all-at-once view
    }

    nextPage() {
        // No longer used in all-at-once view
    }

    votingPreviousPage() {
        if (this.votingCurrentPage > 1) {
            this.votingCurrentPage--;
            this.renderDraggableList();
            this.votingList.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    }

    votingNextPage() {
        if (this.votingCurrentPage < this.votingTotalPages) {
            this.votingCurrentPage++;
            this.renderDraggableList();
            this.votingList.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    }

    updateVotingPaginationControls() {
        // Show pagination only if there are multiple pages
        if (this.votingTotalPages > 1) {
            this.votingPaginationControls.style.display = 'flex';
            this.votingPrevPageBtn.disabled = this.votingCurrentPage === 1;
            this.votingNextPageBtn.disabled = this.votingCurrentPage === this.votingTotalPages;
            this.votingPageInfo.textContent = `Page ${this.votingCurrentPage}`;
        } else {
            this.votingPaginationControls.style.display = 'none';
        }
    }

    deleteNonKeptFromCurrentPage() {
        // Get all items on the current page that are NOT kept
        const itemsToDelete = Array.from(document.querySelectorAll('.anagram-item:not(.kept)'))
            .map((el) => {
                // Extract the original index from the element ID
                const indexMatch = el.id.match(/anagram-(\d+)/);
                return indexMatch ? parseInt(indexMatch[1]) : -1;
            })
            .filter(index => index !== -1);

        // Mark all non-kept items as deleted
        itemsToDelete.forEach((index) => {
            const item = this.allAnagrams[index];
            if (item) {
                this.allAnagrams[index] = { ...item, deleted: true };
            }
        });
    }

    async proceedToRanking() {
        // Get ALL kept anagrams from the entire list (including all pages)
        // We use this.keptAnagrams set which tracks kept items by their original index
        const selectedItems = Array.from(this.keptAnagrams)
            .map(index => this.allAnagrams[index])
            .filter(item => item !== undefined && !item.deleted);

        if (selectedItems.length === 0) {
            this.showError('Please keep at least one anagram!');
            return;
        }

        this.selectedAnagrams = selectedItems;
        this.showScreen(this.loadingScreen);

        try {
            // Extract anagram texts for the backend
            const anagramsToRank = selectedItems.map(item => 
                typeof item === 'object' ? item.anagram : item
            );
            
            const response = await fetch('/api/rank-anagrams', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: this.currentName,
                    anagrams: selectedItems,
                }),
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Error ranking anagrams');
            }

            // Update the allAnagrams with the scored versions
            if (data.ranked) {
                data.ranked.forEach(rankedItem => {
                    const index = this.allAnagrams.findIndex(a => a.anagram === rankedItem.anagram);
                    if (index !== -1) {
                        this.allAnagrams[index].score = rankedItem.score;
                    }
                });
            }

            this.rankedAnagrams = data.ranked;
            this.votingTitle.textContent = this.capitalizeWords(this.currentName);
            this.renderDraggableList();
            this.showScreen(this.votingScreen);
        } catch (error) {
            console.error('Error:', error);
            this.showError('Error ranking anagrams. Please try again.');
            this.showAnagramListScreen();
        }
    }

    renderDraggableList() {
        this.votingList.innerHTML = '';

        // Show all ranked anagrams without pagination
        this.rankedAnagrams.forEach((item, index) => {
            const votingItem = document.createElement('div');
            votingItem.className = 'voting-item';
            votingItem.draggable = true;
            votingItem.dataset.index = index;
            votingItem.dataset.anagram = item.anagram;

            const rankDisplay = document.createElement('span');
            rankDisplay.className = 'ranking-number';
            rankDisplay.textContent = index + 1;
            // Apply medal colors: gold (1), silver (2), bronze (3), neutral (4+)
            if (index === 0) {
                rankDisplay.classList.add('rank-1');
            } else if (index === 1) {
                rankDisplay.classList.add('rank-2');
            } else if (index === 2) {
                rankDisplay.classList.add('rank-3');
            } else {
                rankDisplay.classList.add('rank-neutral');
            }

            const votingItemText = document.createElement('div');
            votingItemText.className = 'voting-item-text';

            const name = document.createElement('div');
            name.className = 'voting-item-name';
            name.textContent = item.anagram;

            votingItemText.appendChild(name);

            votingItem.appendChild(rankDisplay);
            votingItem.appendChild(votingItemText);

            // Drag events
            votingItem.addEventListener('dragstart', (e) => this.handleDragStart(e, votingItem));
            votingItem.addEventListener('dragover', (e) => this.handleDragOver(e));
            votingItem.addEventListener('drop', (e) => this.handleDrop(e, votingItem));
            votingItem.addEventListener('dragend', (e) => this.handleDragEnd(e));

            this.votingList.appendChild(votingItem);
        });
        
        // Use single column for 5 or fewer items, multi-column for more
        if (this.rankedAnagrams.length <= 5) {
            this.votingList.classList.add('single-column');
        } else {
            this.votingList.classList.remove('single-column');
        }
        
        // Hide voting pagination controls since we're showing all items
        this.votingPaginationControls.style.display = 'none';
    }

    handleDragStart(e, item) {
        this.draggedItem = item;
        item.classList.add('dragging');
        e.dataTransfer.effectAllowed = 'move';
    }

    handleDragOver(e) {
        e.preventDefault();
        e.dataTransfer.dropEffect = 'move';
    }

    handleDrop(e, targetItem) {
        e.preventDefault();
        if (!this.draggedItem || this.draggedItem === targetItem) return;

        // Swap the elements
        const allItems = Array.from(this.votingList.children);
        const draggedIndex = allItems.indexOf(this.draggedItem);
        const targetIndex = allItems.indexOf(targetItem);

        if (draggedIndex < targetIndex) {
            targetItem.parentNode.insertBefore(this.draggedItem, targetItem.nextSibling);
        } else {
            targetItem.parentNode.insertBefore(this.draggedItem, targetItem);
        }

        this.updateRankNumbers();
    }

    handleDragEnd(e) {
        if (this.draggedItem) {
            this.draggedItem.classList.remove('dragging');
            this.draggedItem = null;
        }
    }

    updateRankNumbers() {
        const items = Array.from(this.votingList.children);
        
        items.forEach((item, index) => {
            const rankNumber = item.querySelector('.ranking-number');
            rankNumber.textContent = index + 1;
            
            // Update color classes with medal system: gold (1), silver (2), bronze (3), neutral (4+)
            rankNumber.classList.remove('rank-1', 'rank-2', 'rank-3', 'rank-neutral', 'rank-green', 'rank-red');
            if (index === 0) {
                rankNumber.classList.add('rank-1');
            } else if (index === 1) {
                rankNumber.classList.add('rank-2');
            } else if (index === 2) {
                rankNumber.classList.add('rank-3');
            } else {
                rankNumber.classList.add('rank-neutral');
            }
        });
    }

    showResult() {
        // Get all items in their current dragged order from the voting list
        const orderedItems = Array.from(this.votingList.children).map((item) => {
            const anagramText = item.querySelector('.voting-item-name').textContent;
            return this.rankedAnagrams.find((a) => a.anagram === anagramText);
        });

        // Set the title to the capitalized name
        this.resultTitle.textContent = this.capitalizeWords(this.currentName);
        this.originalName.textContent = `Winning Anagrams`;

        this.rankedResultList.innerHTML = '';
        orderedItems.forEach((item, index) => {
            const resultItem = document.createElement('div');
            resultItem.className = 'ranked-result-item';

            const rankNumber = document.createElement('span');
            rankNumber.className = 'ranking-number';
            rankNumber.textContent = index + 1;
            // Apply medal colors: gold (1), silver (2), bronze (3), neutral (4+)
            if (index === 0) {
                rankNumber.classList.add('rank-1');
            } else if (index === 1) {
                rankNumber.classList.add('rank-2');
            } else if (index === 2) {
                rankNumber.classList.add('rank-3');
            } else {
                rankNumber.classList.add('rank-neutral');
            }

            const anagramName = document.createElement('div');
            anagramName.className = 'voting-item-name';
            anagramName.textContent = item.anagram;

            const scoreText = document.createElement('div');
            scoreText.className = 'voting-item-score';
            scoreText.textContent = `Score: ${item.score}`;

            resultItem.appendChild(rankNumber);
            resultItem.appendChild(anagramName);
            resultItem.appendChild(scoreText);

            this.rankedResultList.appendChild(resultItem);
        });

        // Use single column for 5 or fewer items, multi-column for more
        if (orderedItems.length <= 5) {
            this.rankedResultList.classList.add('single-column');
        } else {
            this.rankedResultList.classList.remove('single-column');
        }

        this.showScreen(this.resultScreen);
    }

    restart() {
        this.currentName = '';
        this.allAnagrams = [];
        this.selectedAnagrams = [];
        this.rankedAnagrams = [];
        this.keptAnagrams.clear();
        this.nameInput.value = '';
        this.inputError.style.display = 'none';
        this.showScreen(this.inputScreen);
    }

    initializeTheme() {
        const savedTheme = localStorage.getItem('theme') || 'light';
        this.setTheme(savedTheme);
    }

    setTheme(theme) {
        const html = document.documentElement;
        if (theme === 'dark') {
            html.setAttribute('data-theme', 'dark');
            this.themeToggle.textContent = '🎁';
            localStorage.setItem('theme', 'dark');
        } else {
            html.removeAttribute('data-theme');
            this.themeToggle.textContent = '❄️';
            localStorage.setItem('theme', 'light');
        }
    }

    toggleTheme() {
        const html = document.documentElement;
        const currentTheme = html.getAttribute('data-theme');
        // null or missing attribute = light mode, 'dark' = dark mode
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        this.setTheme(newTheme);
    }

    showError(message) {
        this.inputError.textContent = message;
        this.inputError.style.display = 'block';
    }
}

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    new AnagramApp();
});
