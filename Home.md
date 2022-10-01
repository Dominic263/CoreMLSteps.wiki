# COREML 

## Natural Language Processing

The Natural Language Library analyzes text and has some compelling machine learning capabilities which include but are not limited to:  
* tokenization  
* language detection  
* parts of speech e.g verb, noun, preposition, pronoun, etc  
* named entity recognition  
* lemmatization 

This guide is meant to showcase the steps for supervised machine learning however before we go any further here are some very useful tools provided by Apple's Natural Language Library which comes with CoreML 

### General Steps To Follow When the NLP Library
1. import the NLP Library 

```swift
   import NaturalLanguage
``` 
2. Set up the text to be analyzed 
```swift
   let text: String = "Do what you can, with what you have, where you are.” 
``` 
3. create a tagger using NLTagger with the appropriate tagScheme
```swift 
let tagger = NLTagger(for: String)
```
4. Set Up the NLTagger's ```swift .string ``` component to be the text you want analyzed 
```swift
tagger.string = text
```
5. Enumerate the tags and analyze the results 
```swift

```

## Examples 

### Recognizing the Dominant Language in Text 

```swift 

import NaturalLanguage

// אין עשן בלי אש
//let string = "אין עשן בלי אש"
//let string = "Ich wünsche dir einen guten Morgen!"
let string = "空穴來風，未必無因"
if let language = NLLanguageRecognizer.dominantLanguage(for: string) {
    print("Detected \(language.rawValue.uppercased()) as dominant language for: \n\"\(string)\"")
} else {
    print("Could not recognize language for: \(string)")
}

let languageRecognizer = NLLanguageRecognizer()
//languageRecognizer.languageConstraints = [.english, .spanish, .simplifiedChinese]
languageRecognizer.processString(string)
let languagesWithProbabilities = languageRecognizer.languageHypotheses(withMaximum: 3)
for (language, probability) in languagesWithProbabilities {
    print("Detected \(language.rawValue.uppercased()), probability \(probability)")
}
languageRecognizer.reset()
```

## Tokenization 

```swift
import NaturalLanguage

let text = "Knowledge will give you power, but character respect."
//let text = "אין עשן בלי אש"
//let text = "读书须用意，一字值千金"

let tagger = NLTagger(tagSchemes: [NLTagScheme.tokenType])
tagger.string = text

tagger.enumerateTags(in: text.startIndex..<text.endIndex,
                     unit: NLTokenUnit.word,
                     scheme: NLTagScheme.tokenType,
                     options: [.omitPunctuation, .omitWhitespace]) { (tag, range) -> Bool in
    print(text[range])    
    return true
}
```



## Learning 

Text Classifier example 

```swift
import Foundation
import CreateML

guard let trainingDataFileURL = Bundle.main.url(forResource: "amazon-reviews", withExtension: "json"),
let testingDataFileURL = Bundle.main.url(forResource: "testing-reviews", withExtension: "json") else {
    fatalError("Error! Could not load resource files.")
}

do {
    let trainingDataTable = try MLDataTable(contentsOf: trainingDataFileURL)
    let testingDataTable = try MLDataTable(contentsOf: testingDataFileURL)
    
    let stats = """
    
    ==========================================
    Entries used for training: \(trainingDataTable.size)
    Entries used for testing: \(testingDataTable.size)
    
    """
    print(stats)
    
    let sentimentClassifier = try MLTextClassifier(trainingData: trainingDataTable, textColumn: "text", labelColumn: "label")
    
    let trainingAccuracy = (1.0 - sentimentClassifier.trainingMetrics.classificationError) * 100
    let validationAccuracy = (1.0 - sentimentClassifier.validationMetrics.classificationError) * 100
        
    let evaluationMetrics = sentimentClassifier.evaluation(on: testingDataTable)
    let evaluationAccuracy = (1.0 - evaluationMetrics.classificationError) * 100
    
    let message = """
    
    ==========================================
    Training accuracy: \(trainingAccuracy)
    Validation accuracy: \(validationAccuracy)
    Evaluation accuracy: \(evaluationAccuracy)
    
    """
    print(message)
} catch {
    print(error.localizedDescription)
}

```
