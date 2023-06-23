# Description
Machine learning is the process of a program "learning" a task through the use of various methods. For this learning process I am using a toolkit made by Unity called Ml-Agents. Ml-Agents has PPO (Proximal Policy Optimization) and BC (Behavioural Cloning). I will write further on both of these methods later in the page.
Using PPO and the Ml-Agents toolkit I will make three different games, T-Rex runner, flappy bird and snake. Through giving the self-learning agent rewards and penalties when appropriate I will train it to reach a certain highscore. The most interesting part for me will be which set of rewards and penalties will produce the fastest growth in performance for the agent. After this I can compare the data of the different games and see if I can conclude a pattern of what reward parameters are "optimal" for each game.

**Evaluation Proposal:** Using MLagents, I will make 3 prototype games of which I will compare training times based on different reward settings and difficulty variables.

**Relevance:** The nice thing about MLagents is that every trained agent will be exported as a file and can be applied within the project. This means that if you are struggling with a specific type of behaviour that you need for your project then you can achieve this through machine learning. Train an agent in its own training environment and then simply move it into the main game once you are satisfied with its results. This can also be exported towards completely new projects and is thus reusable. Training itself however can take quite a lot of time (passively) which is why my main focus will be on optimizing the learning parameters to train any agent as fast as possible.

# Justification
Self-learning agents was a concept I had leared a couple of years back and was fascinated by it's possibilities. Looking into machine learning I found the Ml-Agents toolkit and realised that with it I could finally learn a little bit about the topic whilst in the comfort of the software I'm used to. This brought me to playing around with it a little bit and afterwards coming to the question of "but how do I optimise this process". PPO is still a highly valued machine-learning algorithm which I'll write more about later. To make sure I do somewhat understand what the tooling is doing I will look into the workings of PPO so that I can explain myself what makes the random inputs result into a T-rex runner champion. Finally I speculated that despite having 3 completely different games, you can still find what the optimal parameters are for learning by asking the same questions.

# The setup 
The program can be considered successful once it can consistently perform its given task to fullfilment. How does it get to this point? Most machine learning methods follow a similar structure. Let's take learning drawn numbers for example. The program will have to be provided with the drawing of a number and what number it is supposed to represent. It will take the data and, through a training method of choice, find data that it can use to determine if any new given scribble of a number is also a four. Ofcourse if you only have a single drawing of a four then it doesn't have anything to compare it to. In that case it can't really make out what makes the given scribble a four. With this you can see that having a lot of data available results in a better trained program which can more accurately tell if something is the number 4 or not.

### Ml-Agents specifically
With the use of Ml-Agents we immediately encounter 2 issues compared to the previously given example. We do not yet have any data of playing the game and neither do we have a way of saying what "correct" bahaviour looks like. Ml-Agents solves this providing itself with data through playing noumerous times with seemingly random inputs. Within the code of the agent you can then provide rewards and penalties based on the outcome of the random results. You can, for instance, give it a score of -100 when it runs into the wall but reward it on the other hand with 100 points if it makes it past an obstacle. It will then take these points as a scale of how well it did compared to the rest of the attempts and store it in its dataset. Slowly but surely it will figure out what combination of inputs will perform better results than others. But how does it figure this out and adjust to it?

### PPO
PPO or Proximal policy optimization works through making very small changes based on the previous behaviour. When the agent finds a behaviour which led to a large improvement it will retrain how much it learns from this. Restricting how much the agent can improve with every attempt makes for a slower learning process but keeping the improvement steps small makes the learning process less risky. When making large steps during training the chance that together with the improvent a form of behaviour is added to the agent that will hinder its learning process resulting in sometimes not even making it to a successfull end result. The constraint of the impact of the previous behaviour for every attempt also makes it possible to use a different algorithm which increases the speed by a lot. This makes PPO a current (relatively) fast and reliable choice for machine learning.

# Analysis 1
### Data visualisation
Ml-Agents uses tensorflow to display the data is has gathered into a chart. This data is however purely shown as steps(given inputs) and the reward value it has received. When reading this I would have to give extra context for each graph and game since you can't tell immediately what the numbers mean. Because of this reason I choice for the option of creating Excel sheets out of data of my choosing through a script in the unity project.

### Shared parameters
There are a couple of parameters that will stay consistent throughout all of the games to ensure we have similarities despite them being different games. The agents get their inputs through a script called "Decision requester". You can specify how many it will push per second by adjusting the Decision period which is how many "academy steps" the script will wait before inputting another action. Academy steps run at the same speed as fixedupdate() frames. Another similarity for the agents is the behavior parameters. A .yaml file will give all the parameters to the agent. It will control different variables like how much every generation will differ from the one before and how much a good or bad previous generation will influence the next. One big one is also the max amount of steps the agent will run. This will be set for all of them at 5 million and for all of them I will be running 36 prefabs of the same agent to speed up the learning process. (I might change the 36 prefabs later on for the 3rd batch of tests but for now I will maintain this number to better determine what change in parameters gave a better or worse outcome).

### T-rex runner
To begin, the agent is are of it's own position and if it's crouching or not. This way it can tell how high it is during a jump and if it is in a crouched position or not. Other than this it is also paired with a 3dSensor which came with the MLAgents toolkit. It sends out rays which check for hitboxes and uses whatever it hits as observations to adjust it's decision making.

<img width="722" alt="DinoAgent" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/ca98ad13-c726-4ea0-bd5a-bfce4c0454ee">

For this first run it is rewarded for making it past an obstacle with 100 points and when it hits an obstacle will receive a penalty of -100 points.
The agent can both crouch and jump. The obstacles it can encounter are a low block for which it needs to jump, a middle block for which it can both duck and jump and a high block for which it needs to make sure not to jump. As of now there is no increasing of difficulty as the run goes on.

These are the results of the run:

<img width="823" alt="DumbDinoAgentScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/77782aa5-c7df-473a-8121-8ce3420eb8ef">
<img width="823" alt="DumbDinoAgentRewardScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/53446381-bdb7-4d1c-b146-c8df34ed6b80">

The scores for the score and reward score are in this instance pretty much the same as the agent gets a point when passing an obstacle and then also is rewarded with a +100 reward score for making it past said obstacle. It is also good to note that during the start there are a lot more attempts noted down due to the fact that it is still dying incredibly fast. The longer the agent is training and the better it gets the more time will be between each attempt.

### Flappy bird
Just as the agent in T-rex runner the agent in flappy bird is aware of it's own position and has a 3dSensor which will give it information on where the checkpoint is in the pipe and where the pipe itself is. The pipes spawn with a random checkpoint size and position. As of now there is no increasing of difficulty as the run goes on.

<img width="754" alt="BirdAgent" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/39d9c682-dfb1-45c2-99d5-15baafba7727">

For the first run the agent is rewarded for every checkpoint it makes it through and is penalized for hitting the roof/floor and pipes. The penalty to hit the roof and the floor is higher than the penalty for hitting the pipes to encourage it to make it to the pipes during its first moments of training.
The checkpoint reward is 100 points and the penalty for the floor and roof is -500. The penalty for the pipes is only -100 to indicate that hitting the pipes is better than hitting the top or bottom of the environment.

These are the results of the run:

<img width="1009" alt="FlappyBirdDumbScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/f1755fcd-729b-45b2-bebe-054e414fafee">
<img width="1009" alt="FlappyBirdDumbRewardScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/6749ac1b-ba60-4aab-8309-033103eaafbf">

Just as in the T-Rex runner, the score and reward score will be pretty smilar. Unlike the T-Rex runner, the agent for flappy bird is struggling to keep producing highscores. It is getting better on average but still has a frequent amount of first pipe deaths. This is something that I will attempt to improve in the next attempts.

### Snake game
The snake agent has several other obsvervations that it keeps track of. It is aware of the position of the food in its environment, it's own position, what direction it is heading towards, what it's own body length is, what time it last moved and how long it takes for a new move to happen. With snake being game in which you need to keep track of more factors, it will require more variables to keep track of to ensure the agent can create a better image of what is going on during it's training. It also uses a 3dSensor to see in 360 degrees around itself and be aware of it's own body parts in its close proximity.

<img width="400" alt="SnakeAgent" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/bc9c903a-7da7-4b96-8ce8-d4cc0acfd36b">

The snake agent is rewarded for getting the food and will be penalized the same negative amount for hitting the wall or it's own body.
This reward will be 1000 and the penalty is -1000.

These are the results of the run:

<img width="1010" alt="SnakeDumbScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/af8f2179-5588-43a3-8621-895b32ca98ac">
<img width="1009" alt="SnakeDumbRewardScore" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/45b27ecd-cf5d-481d-b11d-0f756fea40bb">

Well... yeah.
This is about the 3rd time that I ran the program throughout the testing fases and I've gotten this result twice now. On the 2nd attempt it did teach itself that more points are to be made by moving to the food. On some attempts however all it could teach itself is that the walls are BAD. Therefore it came to the conclusion that if you don't touch the wall it is the best possible option. It will need another penalty or reward to make sure that it actually moves towards the food and isn't content with just staying in the middle of the board.

# Analysis 2
Now to improve the highscore or learning time we will need to apply some general forms of strategy and implement it through the reward score. The strategies will be different for each agent as the games require their own strategies but flappy bird and snake share a "strategy" which I will get into later.

### T-Rex runner
The first strategy I found for the T-rex runner has to do with how the agent can deal with the oncoming obstacles. For low you MUST jump, but for the other two options you can get away with being permanently crouched. Knowing this I introduced a new reward to the agent for being on the ground. With this is expect to speed up the learning progress but not necessarily the highscore it can get at it's peak. It can still be higher because of it being trained faster resulting in having more time to reach highscores.

These are the results of the run:

<img width="869" alt="DinoAgentScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/30feed73-8b03-4c8a-a8ec-26ee73655c60">
<img width="866" alt="DinoAgentRewardScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/cb569486-7fdb-446f-b4ba-f11a3330ff0e">

As you can see, with this newly added reward the agent managed to get to a score of 500 before 300 seconds whilst the previous agent without the reward for staying on the floor needed about 600 seconds to reach this score. I'd also like to note that the huge gap in the scores was caused by all agents being too good at the game and not losing for the entire duration. I, to still show the data, noted the highscores they got to at the end of the run. The last data at 14000 seconds is therefore not because of the agent failing but because of the duration of training running out.

### Flappy bird
To get to what I mentioned in the introduction of analysis 2, there is something that can be considered a strategy in both Flappy bird and snake. This strategy is... staying alive. Yes it might sound incredibly obvious but by rewarding the agent in flappy bird for every frame that it stays alive it will learn faster that not instantly hitting anything will result in higher reward scores. This should in theory lead it to the behavior of not hitting the roof and floor faster and will result in the agent finding it's way to the first pipes faster as well. 

These are the results of the run:

<img width="1007" alt="FlappyBirdScoreChart2" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/7b3ae608-f6d6-41d6-bf91-6959c8990568">
<img width="1007" alt="FlappyBirdRewardScore2" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/f0182944-5076-40b0-bb00-da388c800d1a">

The results don't really indicate a big improvement. The agent learns pretty fast on it's own that staying alive is a more worthwhile behavior rather than immediately hitting the top or bottom boundary. Adding the staying alive bonus didn't really up the score average and even though it got a better highscore, it didn't show any improvements in its speed of learning at the start which is what I was looking for.

### Snake
For the second round of the snake game I added a penalty of -1 for every move it made. This achieves two behaviors that are good for the snake. First, it will make it that it can't just stay in the middle anymore and avoid dying. Second, to get the highest reward score it will try to minimize the amount of moves it takes to get to the next piece of food.

These are the results of the run:

<img width="1010" alt="SnakeScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/ec1e5265-6641-42d7-b33f-6078781f6126">
<img width="1007" alt="SnakeRewardScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/e505b3a1-5df3-4b8b-880d-0704e0ae63f1">

As you can see there was actual progress made this time but it seems to be hitting a plateau at the start of the 60's. This, I assume, has to do with a lack of information about all of his body parts. With how you can add observations to the script it is difficult to add information about all of the body parts. I will attempt to make a solution for this in the 3rd analysis. Also just as with the flappy bird, there seem to be still a huge amount of agents that never get a point or die very early on. For the last generation I will try to find another solution for this. Also note that despite there being a penalty for moves, the average of the reward points is keeping up with the average of the highscore. This does mean that towards the end, although the highscores weren't getting as much higher we did up finding more consistency.

# Analysis 3
### T-Rex runner
I've not done a 3rd set of training for the T-rex runner since I already reached the point where the agent wasn't dying anymore and reached over thousands of points.

### Flappy bird
With the factors showing that it was still dying a lot at lower scores I tried to give the agent more information and a slightly easier difficulty with the pipes. I've added an additional 2 sensors directions to up its data intake. Other than that I've also made the checkpoint a non raycast target, this way it can look through the checkpoint earlier to have information on the next pipes earlier. This however can also lead to a later realisation on how to dodge the pipes because it won't have the direct indication of CHECKPOINT == GOOD.

These are results of the run:

<img width="1010" alt="FlappyBirdSmartScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/ae13bb19-0a5b-4370-a490-f60feb340fc6">
<img width="1010" alt="FlappyBirdSmartRewardScore" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/5aafeb84-6713-4b9a-84d3-9649325a98b5">

The changes in parameters didn't benefit the outcome. The average has gone down and so has the highscore. This most likely has to do with the fact that it will take the agent longer to learn about how to identifiy where the checkpoint is and how to maneuvre through it. To really find out if this method can yield a higher average I would have to run the training for a total of 50 million steps instead of 5 million. This however would take about 10 hours and do not have the time to complete a training of this length without it interfering with my other work.

### Snake
For snake I did one more training in which I gave it higher penalties based on how far away it died from the food. This is a penalty it receives on top of the already existing penalty and is only applied when hitting a wall. By only making it trigger by hitting a wall it should learn to always be moving towards the target at earlier stages and doensn't change anything once it gets to the point of dying by hitting it's own body. 

These are the results of the run:

<img width="1008" alt="SnakeSmartScoreChart" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/d74f02e4-66a7-4c1e-8cb6-f1c93ce4c699">
<img width="1007" alt="SnakeSmartRewardScore" src="https://github.com/iGeronimo/Advanced-Tools/assets/65030717/4940e811-fb66-4b4b-bcb6-3a8f6a4ada49">

Based on the score chart we can see that despite reaching a better highscore it got a lower average. I lowered the penalty by a factor of 10 and only realised afterwards but in the end that shouldn't change as much of the outcome since I did this for all the penalty and reward factors. You can see however that it reached the 1000 reward score a lot faster than its predecessor. This does show a form on success on the added penalty.

As a potential 4th version of the snake game I wanted to rewrite the agents to work on a 25x25 table which I then give a number on the basis of what is in it. 0 for nothing, 1 for a body part, 2 for the head and 3 for the food. This way I would be able to get rid of the sensors the agent has and give it full awareness of the board at all times. This approach would (I think) result in better highscores as the agent would be able to figure out at some point how not to corner itself in it's own body. For now however I sadly don't have to the time but I might visit at a later point during the summer or next year to try this approach.

# Conclusion
Machine learning is difficult. Through several parameters you can indeed speed up the training times of your agents but it won't always be clear what parameters are ideal for any situation. Having a good basic understanding of what counts as success in a game doesn't always conclude in a good ai. During version 2 of the snake agent I first added points for every moment it was alive but resulted in an even stronger desire to stay in the middle and just not die. Giving it a penalty based on every moment it was alive resulted during one training in it hitting the wall as fast as possible to minimize the penalty points it would get. Finally in version 3 it stopped having these issues by making the penalty bound to the distance from the food. There is not a single set of questions that one can ask for the best parameters. Understand the behavior you're trying to create and still expect to have trial and error to be part of the process.

# Sources
* Bascoul. (2019, Feb 1 (last update)). Ml-Agents/docs/Training-ML-Agents.md at master · bascoul/Ml-Agents. GitHub. https://github.com/bascoul/Ml-Agents/blob/master/docs/Training-ML-Agents.md
* John Schulman, J., Oleg Klimov, O.,Wolski
, F., Dhariwal, P., Radford, A.(2017, July 20). Proximal Policy Optimization https://openai.com/research/openai-baselines-ppo
* Simonini, T. (n.d.# ). Proximal Policy Optimization (PPO) https://huggingface.co/blog/deep-rl-ppo