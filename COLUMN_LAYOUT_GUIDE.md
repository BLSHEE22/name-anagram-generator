# Column Layout Responsive Guide

## Quick Reference

| Anagram Count | Layout | Use Case |
|---|---|---|
| 1-5 | Single Column | Voting screen & Results screen |
| 6+ | Multi-Column (2) | Voting screen & Results screen |

## Visual Examples

### Small Result Set (3-5 anagrams) - Single Column
```
┌─────────────────────────────────┐
│  Rank  │  Anagram              │
├─────────────────────────────────┤
│   1    │  Bright Star          │
│   2    │  Star Bright          │
│   3    │  Rights Bath          │
└─────────────────────────────────┘
```

### Large Result Set (6+ anagrams) - Multi-Column
```
┌──────────────────┬──────────────────┐
│  Rank │ Anagram  │  Rank │ Anagram  │
├──────────────────┼──────────────────┤
│   1   │ Star 1   │   4   │ Star 4   │
│   2   │ Star 2   │   5   │ Star 5   │
│   3   │ Star 3   │   6   │ Star 6   │
└──────────────────┴──────────────────┘
```

## Implementation Details

### CSS Classes

**Default (Multi-Column)**
```css
.voting-list {
    column-count: 2;
    column-gap: 15px;
    column-rule: 1px solid rgba(0, 0, 0, 0.1);
}

.ranked-result-list {
    column-count: 2;
    column-gap: 15px;
    column-rule: 1px solid rgba(0, 0, 0, 0.1);
}
```

**Single Column (5 or fewer items)**
```css
.voting-list.single-column {
    column-count: 1;
    column-gap: 0;
    column-rule: none;
}

.ranked-result-list.single-column {
    column-count: 1;
    column-gap: 0;
    column-rule: none;
}
```

### JavaScript Logic

```javascript
// In populateVotingList() - around line 840
if (this.rankedAnagrams.length <= 5) {
    this.votingList.classList.add('single-column');
} else {
    this.votingList.classList.remove('single-column');
}

// In showResult() - around line 952
if (orderedItems.length <= 5) {
    this.rankedResultList.classList.add('single-column');
} else {
    this.rankedResultList.classList.remove('single-column');
}
```

## Triggering Points

### Voting Screen Layout Change
- Triggered when: `populateVotingList()` is called
- Decision point: Check `this.rankedAnagrams.length`
- Action: Add/remove `.single-column` class

### Results Screen Layout Change
- Triggered when: `showResult()` is called
- Decision point: Check `orderedItems.length`
- Action: Add/remove `.single-column` class

## Theme Support

Both layouts work seamlessly in light and dark themes:

**Light Theme**
- Multi-column: Light rule line between columns
- Single column: No rule line (N/A)

**Dark Theme**
- Multi-column: Dark rule line between columns
- Single column: No rule line (N/A)

## Edge Cases

| Scenario | Behavior |
|---|---|
| Exactly 5 anagrams | Single column ✓ |
| Exactly 6 anagrams | Multi-column ✓ |
| User reorders within 5 | Stays single column ✓ |
| User reorders within 6+ | Stays multi-column ✓ |
| Restart with different name | Recalculates layout ✓ |
| Theme toggle | Layout unaffected ✓ |

## Performance Impact

- **CSS**: Zero overhead - simple property overrides
- **JavaScript**: Minimal - single if/else check per screen display
- **DOM**: No reflow/repaint issues - uses CSS classes

## Maintenance Notes

If you need to change the threshold (currently 5):
1. Update `static/js/app.js` lines 840-845 and 952-957
2. Change `<= 5` to desired number
3. Update documentation

If you need to change multi-column count:
1. Update `column-count` property in CSS
2. Adjust `column-gap` as needed
3. Test layout with various screen sizes
