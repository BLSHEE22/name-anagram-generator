class AnagramApp {
    constructor() {
        this.currentName = '';
        this.allAnagrams = [];
        this.selectedAnagrams = [];
        this.rankedAnagrams = [];
        this.keptAnagrams = new Set();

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
        this.winnerAnagram = document.getElementById('winnerAnagram');
        this.winnerScore = document.getElementById('winnerScore');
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

        this.finishSelectingBtn.addEventListener('click', () => this.proceedToVoting());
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

    async proceedToVoting() {
        // Get all non-deleted anagrams
        const selectedItems = Array.from(document.querySelectorAll('.anagram-item:not(.deleted)'))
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
            this.renderVotingList();
            this.showScreen(this.votingScreen);
        } catch (error) {
            console.error('Error:', error);
            this.showError('Error ranking anagrams. Please try again.');
            this.showAnagramListScreen();
        }
    }

    renderVotingList() {
        this.votingList.innerHTML = '';
        this.selectedWinner = null;
        this.confirmWinnerBtn.disabled = true;

        this.rankedAnagrams.forEach((item) => {
            const votingItem = document.createElement('div');
            votingItem.className = 'voting-item';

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

            const checkbox = document.createElement('div');
            checkbox.className = 'voting-item-checkbox';
            checkbox.textContent = '✓';

            votingItem.appendChild(votingItemText);
            votingItem.appendChild(checkbox);

            votingItem.addEventListener('click', () => {
                document.querySelectorAll('.voting-item').forEach((item) => {
                    item.classList.remove('selected');
                });
                votingItem.classList.add('selected');
                this.selectedWinner = item;
                this.confirmWinnerBtn.disabled = false;
            });

            this.votingList.appendChild(votingItem);
        });
    }

    showResult() {
        if (!this.selectedWinner) {
            this.showError('Please select a winner!');
            return;
        }

        this.originalName.textContent = `Original name: ${this.currentName}`;
        this.winnerAnagram.textContent = this.selectedWinner.anagram;
        this.winnerScore.textContent = `Confidence score: ${this.selectedWinner.score}`;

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
