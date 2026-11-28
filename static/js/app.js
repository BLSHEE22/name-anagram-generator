class AnagramApp {
    constructor() {
        this.currentName = '';
        this.allAnagrams = [];
        this.selectedAnagrams = [];
        this.rankedAnagrams = [];
        this.keptAnagrams = new Set();
        this.draggedItem = null;

        this.initializeElements();
        this.attachEventListeners();
    }

    initializeElements() {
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

        // Anagram list screen
        this.anagramsList = document.getElementById('anagramsList');
        this.anagramCount = document.getElementById('anagramCount');
        this.finishSelectingBtn = document.getElementById('finishSelectingBtn');

        // Voting screen
        this.votingList = document.getElementById('votingList');
        this.confirmWinnerBtn = document.getElementById('confirmWinnerBtn');
        this.backVotingBtn = document.getElementById('backVotingBtn');

        // Result screen
        this.rankedResultList = document.getElementById('rankedResultList');
        this.originalName = document.getElementById('originalName');
        this.restartBtn = document.getElementById('restartBtn');

        // Toast
        this.toast = document.getElementById('toast');
    }

    attachEventListeners() {
        this.submitBtn.addEventListener('click', () => this.handleInputSubmit());
        this.nameInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') this.handleInputSubmit();
        });

        this.finishSelectingBtn.addEventListener('click', () => this.proceedToRanking());
        this.confirmWinnerBtn.addEventListener('click', () => this.showResult());
        this.backVotingBtn.addEventListener('click', () => this.showAnagramListScreen());
        this.restartBtn.addEventListener('click', () => this.restart());
    }

    showScreen(screenName) {
        document.querySelectorAll('.screen').forEach((screen) => {
            screen.classList.remove('active');
        });
        screenName.classList.add('active');
    }

    async handleInputSubmit() {
        const name = this.nameInput.value.trim();

        if (!name) {
            this.showError('Please enter a name');
            return;
        }

        this.currentName = name;
        this.selectedAnagrams = [];
        this.keptAnagrams.clear();
        this.inputError.style.display = 'none';

        this.showScreen(this.loadingScreen);

        try {
            const response = await fetch('/api/generate-anagrams', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name }),
            });

            const data = await response.json();

            if (!response.ok) {
                this.showError(data.error || 'Error generating anagrams');
                this.showScreen(this.inputScreen);
                return;
            }

            if (data.anagrams.length === 0) {
                this.showError('No anagrams found. Try a longer name!');
                this.showScreen(this.inputScreen);
                return;
            }

            this.allAnagrams = data.anagrams;
            this.showAnagramListScreen();
        } catch (error) {
            console.error('Error:', error);
            this.showError('An error occurred. Please try again.');
            this.showScreen(this.inputScreen);
        }
    }

    showAnagramListScreen() {
        this.anagramsList.innerHTML = '';
        this.keptAnagrams.clear();
        this.renderAnagramList();
        this.showScreen(this.anagramListScreen);
    }

    renderAnagramList() {
        this.anagramsList.innerHTML = '';
        
        this.allAnagrams.forEach((anagram, index) => {
            const item = document.createElement('div');
            item.className = 'anagram-item';
            item.id = `anagram-${index}`;

            const textDiv = document.createElement('div');
            textDiv.className = 'anagram-text';
            textDiv.textContent = anagram;

            const actionsDiv = document.createElement('div');
            actionsDiv.className = 'anagram-actions';

            const keepBtn = document.createElement('button');
            keepBtn.className = 'btn-keep';
            keepBtn.textContent = '♡ Keep';
            keepBtn.addEventListener('click', () => this.toggleKeep(index, item, keepBtn));

            const deleteBtn = document.createElement('button');
            deleteBtn.className = 'btn-delete';
            deleteBtn.textContent = '✕ Delete';
            deleteBtn.addEventListener('click', () => this.toggleDelete(index, item));

            actionsDiv.appendChild(keepBtn);
            actionsDiv.appendChild(deleteBtn);

            item.appendChild(textDiv);
            item.appendChild(actionsDiv);

            this.anagramsList.appendChild(item);
        });

        this.updateAnagramCount();
    }

    toggleKeep(index, element, button) {
        if (this.keptAnagrams.has(index)) {
            this.keptAnagrams.delete(index);
            element.classList.remove('kept');
            button.textContent = '♡ Keep';
        } else {
            this.keptAnagrams.add(index);
            element.classList.add('kept');
            button.textContent = '♥ Kept';
            // Remove deleted state if it was deleted
            element.classList.remove('deleted');
        }
        this.updateAnagramCount();
    }

    toggleDelete(index, element) {
        if (element.classList.contains('deleted')) {
            element.classList.remove('deleted');
            // Restore to previous state
            if (this.keptAnagrams.has(index)) {
                element.classList.add('kept');
            }
        } else {
            element.classList.add('deleted');
            // Remove from kept if it was kept
            this.keptAnagrams.delete(index);
        }
        this.updateAnagramCount();
    }

    updateAnagramCount() {
        const keptCount = this.keptAnagrams.size;
        const deletedCount = document.querySelectorAll('.anagram-item.deleted').length;
        const availableCount = this.allAnagrams.length - deletedCount;
        
        this.anagramCount.textContent = `${availableCount} anagrams available • ${keptCount} kept`;
        
        // Enable button only if there are kept or available anagrams
        this.finishSelectingBtn.disabled = availableCount === 0;
    }

    async proceedToRanking() {
        // Get only kept anagrams
        const selectedItems = Array.from(document.querySelectorAll('.anagram-item.kept'))
            .map((el) => {
                const index = Array.from(this.anagramsList.children).indexOf(el);
                return this.allAnagrams[index];
            });

        if (selectedItems.length === 0) {
            this.showError('Please keep at least one anagram!');
            return;
        }

        this.selectedAnagrams = selectedItems;
        this.showScreen(this.loadingScreen);

        try {
            const response = await fetch('/api/rank-anagrams', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: this.currentName,
                    anagrams: this.selectedAnagrams,
                }),
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Error ranking anagrams');
            }

            this.rankedAnagrams = data.ranked;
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

        this.rankedAnagrams.forEach((item, index) => {
            const votingItem = document.createElement('div');
            votingItem.className = 'voting-item';
            votingItem.draggable = true;
            votingItem.dataset.index = index;
            votingItem.dataset.anagram = item.anagram;

            const rankDisplay = document.createElement('span');
            rankDisplay.className = 'ranking-number';
            rankDisplay.textContent = index + 1;

            const votingItemText = document.createElement('div');
            votingItemText.className = 'voting-item-text';

            const name = document.createElement('div');
            name.className = 'voting-item-name';
            name.textContent = item.anagram;

            const score = document.createElement('div');
            score.className = 'voting-item-score';
            score.textContent = `Score: ${item.score}`;

            votingItemText.appendChild(name);
            votingItemText.appendChild(score);

            votingItem.appendChild(rankDisplay);
            votingItem.appendChild(votingItemText);

            // Drag events
            votingItem.addEventListener('dragstart', (e) => this.handleDragStart(e, votingItem));
            votingItem.addEventListener('dragover', (e) => this.handleDragOver(e));
            votingItem.addEventListener('drop', (e) => this.handleDrop(e, votingItem));
            votingItem.addEventListener('dragend', (e) => this.handleDragEnd(e));

            this.votingList.appendChild(votingItem);
        });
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
        });
    }

    showResult() {
        // Get the current order from the DOM
        const orderedItems = Array.from(this.votingList.children).map((item) => {
            const anagramText = item.querySelector('.voting-item-name').textContent;
            return this.rankedAnagrams.find((a) => a.anagram === anagramText);
        });

        this.originalName.textContent = `Original name: ${this.currentName}`;

        this.rankedResultList.innerHTML = '';
        orderedItems.forEach((item, index) => {
            const resultItem = document.createElement('div');
            resultItem.className = 'ranked-result-item';

            const rankNumber = document.createElement('span');
            rankNumber.className = 'ranking-number';
            rankNumber.textContent = index + 1;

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

    showError(message) {
        this.inputError.textContent = message;
        this.inputError.style.display = 'block';
    }
}

// Initialize app when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    new AnagramApp();
});
