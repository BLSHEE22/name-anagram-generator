class AnagramApp {
    constructor() {
        this.currentName = '';
        this.allAnagrams = [];
        this.selectedAnagrams = [];
        this.rankedAnagrams = [];
        this.currentCardIndex = 0;
        this.touchStart = null;
        this.touchEnd = null;
        this.isAnimating = false;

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
        this.swipeScreen = document.getElementById('swipeScreen');
        this.votingScreen = document.getElementById('votingScreen');
        this.resultScreen = document.getElementById('resultScreen');

        // Swipe screen
        this.cardStack = document.getElementById('cardStack');
        this.currentIndex = document.getElementById('currentIndex');
        this.totalAnagrams = document.getElementById('totalAnagrams');
        this.acceptBtn = document.getElementById('acceptBtn');
        this.rejectBtn = document.getElementById('rejectBtn');
        this.progressFill = document.getElementById('progressFill');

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

        this.acceptBtn.addEventListener('click', () => this.acceptCard());
        this.rejectBtn.addEventListener('click', () => this.rejectCard());

        this.confirmWinnerBtn.addEventListener('click', () => this.showResult());
        this.backVotingBtn.addEventListener('click', () => this.showSwipeScreen());
        this.restartBtn.addEventListener('click', () => this.restart());

        // Touch support for swiping
        document.addEventListener('touchstart', (e) => this.handleTouchStart(e), false);
        document.addEventListener('touchend', (e) => this.handleTouchEnd(e), false);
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
        this.currentCardIndex = 0;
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
            this.showSwipeScreen();
        } catch (error) {
            console.error('Error:', error);
            this.showError('An error occurred. Please try again.');
            this.showScreen(this.inputScreen);
        }
    }

    showSwipeScreen() {
        this.currentCardIndex = 0;
        this.renderCards();
        this.totalAnagrams.textContent = this.allAnagrams.length;
        this.updateProgress();
        this.showScreen(this.swipeScreen);
    }

    renderCards() {
        this.cardStack.innerHTML = '';

        // Create cards for current and next 2 anagrams (for stacking effect)
        for (let i = this.currentCardIndex; i < Math.min(this.currentCardIndex + 3, this.allAnagrams.length); i++) {
            const card = this.createCard(this.allAnagrams[i], i === this.currentCardIndex);
            this.cardStack.appendChild(card);
        }

        this.updateCardNumbers();
    }

    createCard(anagramText, isCurrent) {
        const card = document.createElement('div');
        card.className = 'card';
        if (!isCurrent) {
            card.style.transform = `scale(${0.95 - (this.cardStack.children.length - 1) * 0.02}) translateY(${(this.cardStack.children.length - 1) * 10}px)`;
        }

        const cardTitle = document.createElement('div');
        cardTitle.className = 'card-title';
        cardTitle.textContent = 'Your Anagram';

        const cardContent = document.createElement('div');
        cardContent.className = 'card-content';
        cardContent.textContent = anagramText;

        const cardHint = document.createElement('div');
        cardHint.className = 'card-hint';
        cardHint.textContent = '← Swipe left to reject • Swipe right to accept →';

        card.appendChild(cardTitle);
        card.appendChild(cardContent);
        card.appendChild(cardHint);

        if (isCurrent) {
            card.addEventListener('touchstart', (e) => this.handleCardTouchStart(e, card));
            card.addEventListener('touchmove', (e) => this.handleCardTouchMove(e, card));
            card.addEventListener('touchend', (e) => this.handleCardTouchEnd(e, card));
        }

        return card;
    }

    animateShuffleLetters(element, targetText, originalName) {
        const chars = targetText.split('');
        const duration = 800; // milliseconds
        const fps = 60;
        const frames = Math.round((duration / 1000) * fps);

        let frame = 0;
        let display = originalName.split('');

        const animate = () => {
            if (frame < frames) {
                // Gradually reveal the target text
                const progress = frame / frames;
                const revealCount = Math.floor(chars.length * progress);

                // Shuffle unrevealed characters
                for (let i = revealCount; i < display.length; i++) {
                    if (Math.random() > 0.5 || display[i] === ' ') {
                        display[i] = chars[i];
                    } else {
                        const randomChar = chars[Math.floor(Math.random() * chars.length)];
                        display[i] = randomChar;
                    }
                }

                // Gradually show revealed characters
                for (let i = 0; i < revealCount; i++) {
                    display[i] = chars[i];
                }

                element.textContent = display.join('');
                frame++;
                requestAnimationFrame(animate);
            } else {
                element.textContent = targetText;
            }
        };

        animate();
    }

    handleCardTouchStart(e, card) {
        this.touchStart = e.changedTouches[0].clientX;
        card.classList.add('dragging');
    }

    handleCardTouchMove(e, card) {
        if (!this.touchStart) return;
        const touchCurrent = e.changedTouches[0].clientX;
        const diff = touchCurrent - this.touchStart;
        const angle = (diff / window.innerWidth) * 20;

        card.style.transform = `translateX(${diff}px) rotateZ(${angle}deg)`;
    }

    handleCardTouchEnd(e, card) {
        if (!this.touchStart) return;

        const touchEnd = e.changedTouches[0].clientX;
        const diff = touchEnd - this.touchStart;
        const threshold = window.innerWidth * 0.3;

        card.classList.remove('dragging');

        if (Math.abs(diff) > threshold) {
            if (diff > 0) {
                this.acceptCard();
            } else {
                this.rejectCard();
            }
        } else {
            card.style.transform = '';
        }

        this.touchStart = null;
    }

    handleTouchStart(e) {
        this.touchStart = e.changedTouches[0].clientX;
    }

    handleTouchEnd(e) {
        this.touchEnd = e.changedTouches[0].clientX;
        this.handleSwipe();
    }

    handleSwipe() {
        if (!this.touchStart || !this.touchEnd) return;

        const diff = this.touchStart - this.touchEnd;
        const threshold = 50;

        if (Math.abs(diff) < threshold) return;

        if (diff > 0) {
            // Swiped left
            this.rejectCard();
        } else {
            // Swiped right
            this.acceptCard();
        }

        this.touchStart = null;
        this.touchEnd = null;
    }

    acceptCard() {
        if (this.isAnimating) return;

        const currentCard = this.cardStack.children[0];
        if (!currentCard) return;

        this.isAnimating = true;
        const anagram = this.allAnagrams[this.currentCardIndex];
        this.selectedAnagrams.push(anagram);

        currentCard.classList.add('swiped-right');

        setTimeout(() => {
            this.currentCardIndex++;
            this.updateProgress();

            if (this.currentCardIndex >= this.allAnagrams.length) {
                this.showVotingScreen();
            } else {
                this.renderCards();
            }

            this.isAnimating = false;
        }, 400);
    }

    rejectCard() {
        if (this.isAnimating) return;

        const currentCard = this.cardStack.children[0];
        if (!currentCard) return;

        this.isAnimating = true;
        currentCard.classList.add('swiped-left');

        setTimeout(() => {
            this.currentCardIndex++;
            this.updateProgress();

            if (this.currentCardIndex >= this.allAnagrams.length) {
                if (this.selectedAnagrams.length === 0) {
                    this.showError('Please select at least one anagram!');
                    this.showSwipeScreen();
                } else {
                    this.showVotingScreen();
                }
            } else {
                this.renderCards();
            }

            this.isAnimating = false;
        }, 400);
    }

    updateCardNumbers() {
        this.currentIndex.textContent = this.currentCardIndex + 1;
    }

    updateProgress() {
        const progress = ((this.currentCardIndex) / this.allAnagrams.length) * 100;
        this.progressFill.style.width = `${Math.min(progress, 100)}%`;
    }

    async showVotingScreen() {
        if (this.selectedAnagrams.length === 0) {
            this.showError('Please select at least one anagram!');
            this.showSwipeScreen();
            return;
        }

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
            this.showSwipeScreen();
        }
    }

    renderVotingList() {
        this.votingList.innerHTML = '';
        this.selectedWinner = null;
        this.confirmWinnerBtn.disabled = true;

        this.rankedAnagrams.forEach((item, index) => {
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
        this.currentCardIndex = 0;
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
