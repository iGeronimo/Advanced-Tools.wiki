# Description
Machine learning is the process of a program "learning" a task through the use of various methods. For this learning process I am using a toolkit made by Unity called Ml-Agents. Ml-Agents has PPO (Proximal Policy Optimization) and BC (Behavioural Cloning). I will write further on both of these methods later in the page.
Using PPO and the Ml-Agents toolkit I will make three different games, T-Rex runner, flappy bird and snake. Through giving the self-learning agent rewards and penalties when appropriate I will train it to reach a certain highscore. The most interesting part for me will be which set of rewards and penalties will produce the fastest growth in performance for the agent. After this I can compare the data of the different games and see if I can conclude a pattern of what reward parameters are "optimal" for each game.

**Evaluation Proposal:** Using MLagents, I will make 3 prototype games of which I will compare training times based on different reward settings and difficulty variables.

**Relevance:** The nice thing about MLagents is that every trained agent will be exported as a file and can be applied within the project. This means that if you are struggling with a specific type of behaviour that you need for your project then you can achieve this through machine learning. Train an agent in its own training environment and then simply move it into the main game once you are satisfied with its results. This can also be exported towards completely new projects and is thus reusable. Training itself however can take quite a lot of time (passively) which is why my main focus will be on optimizing the learning parameters to train any agent as fast as possible.

# Justification
Self-learning agents was a concept I had leared a couple of years back and was fascinated by it's possibilities. Looking into machine learning I found the Ml-Agents toolkit and realised that with it I could finally learn a little bit about the topic whilst in the comfort of the software I'm used to. This brought me to playing around with it a little bit and afterwards coming to the question of "but how do I optimise this process". To make sure I do somewhat understand what the tooling is doing I will look into the workings of PPO so that I can explain myself what makes the random inputs result into a T-rex runner champion. Finally I speculated that despite having 3 completely different games, you can still find what the optimal parameters are for learning by asking the same questions.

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

### Flappy bird
Just as the agent in T-rex runner the agent in flappy bird is aware of it's own position and has a 3dSensor which will give it information on where the checkpoint is in the pipe and where the pipe itself is. The pipes spawn with a random checkpoint size and position. As of now there is no increasing of difficulty as the run goes on.

//Image

For the first run the agent is rewarded for every checkpoint it makes it through and is penalized for hitting the roof/floor and pipes. The penalty to hit the roof and the floor is higher than the penalty for hitting the pipes to encourage it to make it to the pipes during its first moments of training.
The checkpoint reward is 100 points and the penalty for the floor and roof is -500. The penalty for the pipes is only -100 to indicate that hitting the pipes is better than hitting the top or bottom of the environment.

These are the results of the run:

### Snake game
The snake agent has several other obsvervations that it keeps track of. It is aware of the position of the food in its environment, it's own position, what direction it is heading towards, what it's own body length is, what time it last moved and how long it takes for a new move to happen. With snake being game in which you need to keep track of more factors, it will require more variables to keep track of to ensure the agent can create a better image of what is going on during it's training. It also uses a 3dSensor to see in 360 degrees around itself and be aware of it's own body parts in its close proximity.

//Image

The snake agent is rewarded for getting the food and will be penalized the same negative amount for hitting the wall or it's own body.
This reward will be 1000 and the penalty is -1000.

These are the results of the run:


# Sources
* Bascoul. (2019, Feb 1 (last update)). Ml-Agents/docs/Training-ML-Agents.md at master · bascoul/Ml-Agents. GitHub. https://github.com/bascoul/Ml-Agents/blob/master/docs/Training-ML-Agents.md
* John Schulman, J., Oleg Klimov, O.,Wolski
, F., Dhariwal, P., Radford, A.(2017, July 20). Proximal Policy Optimization https://openai.com/research/openai-baselines-ppo
* Simonini, T. (n.d.# ). Proximal Policy Optimization (PPO) https://huggingface.co/blog/deep-rl-ppo