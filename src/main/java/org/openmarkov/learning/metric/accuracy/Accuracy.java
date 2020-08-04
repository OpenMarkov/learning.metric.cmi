package org.openmarkov.learning.metric.accuracy;


import org.openmarkov.core.action.AddLinkEdit;
import org.openmarkov.core.action.BaseLinkEdit;
import org.openmarkov.core.action.PNEdit;
import org.openmarkov.core.action.RemoveLinkEdit;
import org.openmarkov.core.io.database.CaseDatabase;
import org.openmarkov.core.model.graph.Link;
import org.openmarkov.core.model.network.Node;
import org.openmarkov.core.model.network.ProbNet;
import org.openmarkov.core.model.network.Variable;
import org.openmarkov.core.model.network.potential.PotentialRole;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.learning.algorithm.scoreAndSearch.cache.Cache;
import org.openmarkov.learning.algorithm.scoreAndSearch.metric.Metric;
import org.openmarkov.learning.algorithm.scoreAndSearch.metric.annotation.MetricType;
import org.openmarkov.learning.core.util.Util;
import org.openmarkov.learning.metric.util.MetricUtils;

import javax.swing.event.UndoableEditEvent;
import java.util.*;
import java.util.stream.Collector;
import java.util.stream.Collectors;

import static org.openmarkov.learning.metric.util.MetricUtils.buildAbsoluteFreqCrossTab;
import static org.openmarkov.learning.metric.util.MetricUtils.getAbsoluteFrequencies;

@MetricType(name = "Accuracy", classConditionedMetric = true)
public class Accuracy extends Metric {


    //Frequencies of each value for the class variable
    private double[] freqRootNode;

    //Frequencies two-dimensional crosstab for an attribute and the class variable
    private Map<String, double[][]> crossTabs = new HashMap<>();
    //Three dimensional crosstab: attribute, parent, class
    private Map<String, double[][][]> _2ndLevelCrosstab = new HashMap<>();
    //Flag to use relations between attributes apart from the class (augmented NB)
    private boolean notSoNaive = false;

    private final double ZERO_PROB = 0.000001;
    protected String classVariable;
    protected MetricUtils utils;


    private int[][] training;
    private int[][] test;


    @Override
    public double score(TablePotential nodePotential) {
        double score = 0.0;
        if(!notSoNaive){
            score = scoreNB(nodePotential);
        }else{
            score = scoreAugmentedNet(new Variable[]{nodePotential.getVariable(0), nodePotential.getVariable(1)});
        }
        return score;
    }

    @Override
    public double getScore(PNEdit edit) {
        if(notSoNaive){
            initCache();
            return score(new TablePotential(Arrays.asList( ((BaseLinkEdit) edit).getVariable1(),
                    ((BaseLinkEdit) edit).getVariable2()), PotentialRole.CONDITIONAL_PROBABILITY));
        }else
            return super.getScore(edit);
    }


    /**
     * Return the score for an augmented NB model
     * @param v list of pairs of variables representing the current model
     * @return
     */
    private double scoreAugmentedNet(Variable[] v){
        LinkedList<Variable[]> augmentedNet = new LinkedList<>();

        getNonRootNodes().stream().filter(n-> n.getNumParents()>1).collect(Collectors.toList()).forEach(node->{
            augmentedNet.add(new Variable[]{node.getVariable(),
                                            node.getParents().stream().filter(n -> n != getRootNode()).collect(Collectors.toList()).get(0).getVariable()});
        });

        if(!v[0].getName().equals(getRootNode().getName()) && !v[1].getName().equals(getRootNode().getName())){
            augmentedNet.add(v);
        }else{
            getNonRootNodes().stream().filter(n->n.getNumParents()<2 && !n.getName().equals(v[1].getName())).forEach(tail ->{
                augmentedNet.add(new Variable[]{v[1], tail.getVariable()});
            });
        }

        return computeAugmentedNetAccuracy(augmentedNet);
    }


    private double scoreNB(TablePotential nodePotential){
        List<Variable> variables = new ArrayList<>();
        variables.add(nodePotential.getVariable(1));
        if(!probNet.getLinks().isEmpty()){
            variables.addAll(probNet.getLinks().stream().map(Link::getNode2).map(Node::getVariable).collect(Collectors.toList()));
        }
        return computeNetAccuracy(caseDatabase, probNet, variables);
    }


    /**
     * Computes the bayesian net accuracy
     * @param cdb cases to check the accuracy of the model
     * @param net bayesian net under test
     * @param variables list of variables that conforms the model
     * @return accuracy value
     */
    public double computeNetAccuracy(CaseDatabase cdb, ProbNet net, List<Variable> variables){
        int counter = 0;

        for (int[] row : this.test) {
            int predictedClass = predictClassValue(row, variables);
            if(row[getClassVariableIndex()]==predictedClass){
                counter++;
            }
        }
        return (double) counter/this.test.length;
    }


    /**
     * Computes the accuracy of an augmented NB net
     * @param variables
     * @return
     */
    public double computeAugmentedNetAccuracy(List<Variable[]> variables){

        int counter = 0;

        for (int[] row : caseDatabase.getCases()) {
            int predictedClass = predictClassValueAugmentedNB(row, variables);
            if(row[getClassVariableIndex()]==predictedClass){
                counter++;
            }
        }
        return (double) counter/caseDatabase.getNumCases();
    }


    /**
     * Checks the most probable class for an instance given an specific model
     * @param row case used to predict the class
     * @param variables list of variables that conform the model
     * @return the most probable class
     */
    public int predictClassValue(int[] row, Collection<Variable> variables){
        double[] probs = getProbRootNode();

        for(String variable : variables.stream().map(Variable::getName).collect(Collectors.toList())){
            int index = getIndexVariable(variable);
            for(int i=0; i<freqRootNode.length;i++){
                probs[i]*= ((Math.max(crossTabs.get(variable)[row[index]][i], ZERO_PROB))/freqRootNode[i]);
            }
        }

        return getIndexOfMaxValue(probs);
    }

    /**
     * Returns the most probable class value given a case and an augmented NB model
     * @param row
     * @param van
     * @return
     */
    public int predictClassValueAugmentedNB(int[] row, List<Variable[]> van){
        double[] probs = getProbRootNode();

        for(String variable : getNonRootNodes().stream().map(Node::getVariable).map(Variable::getName).collect(Collectors.toList())){
            int index = getIndexVariable(variable);
            for(int i=0; i<freqRootNode.length;i++){
                probs[i]*= ((Math.max(crossTabs.get(variable)[row[index]][i], ZERO_PROB))/freqRootNode[i]);
            }
        }

        van.forEach(arc->{
            probs[row[getClassVariableIndex()]] *= getProb(arc[0], arc[1], row);
        });

        return getIndexOfMaxValue(probs);
    }


    protected double getProb(Variable tail, Variable head, int[] row){
        double[][][] ct = _2ndLevelCrosstab.get(tail.getName()+"-"+head.getName());
        double count = 0;

        double value = ct[row[getIndexVariable(tail)]][row[getIndexVariable(head)]][row[getClassVariableIndex()]];
        for(int i=0; i < tail.getNumStates(); i++){
            count+=ct[i][row[getIndexVariable(head)]][row[getClassVariableIndex()]];
        }

        return (double) value/count;
    }



    private double[][] buildProbDistributionForNode(Node n){
        TablePotential potential = getAbsoluteFrequencies(probNet, caseDatabase, getRootNode(), new ArrayList<>(Arrays.asList(getRootNode().getVariable(), n.getVariable())), this.training);
        double[][] crossTab = new double[n.getVariable().getNumStates()][getRootNode().getVariable().getNumStates()];
        int rootStates = getRootNode().getVariable().getNumStates();

        for(int i=0; i<n.getVariable().getNumStates();i++){
            crossTab[i]=Arrays.copyOfRange(potential.getValues(), i*rootStates, (i+1)*rootStates);
        }
        return crossTab;
    }


    private void initializeDatasets(CaseDatabase cdb, int sampleFraction){

        if(this.training==null || this.test==null){
            int sampleSize = cdb.getNumCases()/sampleFraction;
            int maxCase = new Random().nextInt(cdb.getNumCases()-sampleSize-1);

            this.test= Arrays.copyOfRange(cdb.getCases(), maxCase, maxCase+sampleSize);
            this.training = new int[cdb.getNumCases()-sampleSize][];

            for(int i = 0; i<maxCase;i++){
                this.training[i]=cdb.getCases()[i];
            }
            for(int i=maxCase+sampleSize; i<cdb.getNumCases();i++){
                this.training[i-sampleSize]=cdb.getCases()[i];
            }

        }
    }



    /**
     * Computes the probabilities for each class value
     * @return array with probability values
     */
    private double[] getProbRootNode(){
        double[] freq = Util.getAbsoluteFreq(probNet, caseDatabase, getRootNode()).getValues();
        for(int i =0; i<freq.length;i++){
            freq[i]=freq[i]/caseDatabase.getNumCases();
        }
        return freq;
    }


    @Override
    protected void initCache() {
        this.cache = new Cache();
        initializeDatasets(caseDatabase, 10);
        utils = new MetricUtils(probNet, classVariable);
        cachedNodeScores = new HashMap<String, Double>();
        cache.flush(probNet);
        cachedScore = 0;
        this.freqRootNode=(this.freqRootNode==null)?Util.getAbsoluteFreq(probNet, caseDatabase, getRootNode()).getValues():this.freqRootNode;

        if(notSoNaive){
            getNonRootNodes().forEach(n1->{
                crossTabs.put(n1.getName(), buildProbDistributionForNode(n1));
                getNonRootNodes().forEach(n2->{
                    build2ndLevelProbDistribution(n1, n2);
                });
            });

        }else{
            getNonRootNodes().forEach(n ->{
                crossTabs.put(n.getName(), buildProbDistributionForNode(n));
            });
            getNonRootNodes().forEach(node ->{
                BaseLinkEdit edit = new AddLinkEdit(probNet, getRootNode().getVariable(), node.getVariable(), true);
                cache.cacheScore(edit, this.scoreEdit(edit, false));
            });
        }
    }



    protected double[][][] build2ndLevelProbDistribution(Node n1, Node n2){
        TablePotential potential = buildAbsoluteFreqCrossTab(probNet, caseDatabase, n1, n2, getRootNode(),  caseDatabase.getCases());
        int rootStates = getRootNode().getVariable().getNumStates();
        int fstStates = n1.getVariable().getNumStates();
        int sndStates = n2.getVariable().getNumStates();
        double[][][] crossTab = new double[fstStates][sndStates][rootStates];

        for(int i=0; i<fstStates;i++){
            double[][] tmp = new double[sndStates][rootStates];
            for(int j=0; j<sndStates; j++){
                tmp[j]=Arrays.copyOfRange(potential.getValues(), i*sndStates*rootStates+j*rootStates, i*sndStates*rootStates+(j+1)*rootStates);
            }
           crossTab[i] = tmp;
        }
        _2ndLevelCrosstab.put(n1.getName()+"-"+n2.getName(), crossTab);
        return crossTab;
    }


    private int getIndexOfMaxValue(double[] probs){
        int hProbClass=0;
        double max=0.0;

        for(int i=0; i< probs.length; i++){
            if(probs[i]>max){
                max=probs[i];
                hProbClass=i;
            }
        }

        return hProbClass;
    }


    public void resetCache(){
        this.cache=null;
    }




    /**
     * Scores the associated network with the link given in the received edition added. We only have to recalculate the score
     * of the destination node.
     *
     * @param edition <code>BaseLinkEdit</code>
     * @param change  <code>boolean</code> indicates whether the edition is definitive (UndoableEditHappened called this method) or not.
     * @return <code>double</code> score of the net with the given edition
     */
    protected double scoreEdit(BaseLinkEdit edition, boolean change) {
        return score(getAbsoluteFrequencies(probNet, caseDatabase, getRootNode(), new ArrayList<>(Arrays.asList(getRootNode().getVariable(), edition.getVariable2())), this.training ));
    }

    protected double score(AddLinkEdit edition, boolean change) {
        return scoreEdit(edition, change);
    }

    protected double score(RemoveLinkEdit edition, boolean change) {
        return scoreEdit(edition, change);
    }

    protected List<Node> getNonRootNodes(){
        return utils.getNonRootNodes();
    }

    private int getIndexVariable(String name){
        return caseDatabase.getVariables().indexOf(caseDatabase.getVariable(name));
    }

    private int getIndexVariable(Variable variable){
        return caseDatabase.getVariables().indexOf(variable);
    }

    private int getClassVariableIndex(){
        return caseDatabase.getVariables().indexOf(caseDatabase.getVariable(classVariable));
    }

    protected Node getRootNode(){
        return utils.getRootNode();
    }

    public void setClassVariable(String classVariable) {
        this.classVariable = classVariable;
    }

    public void setNotSoNaive(boolean notSoNaive) {
        this.notSoNaive = notSoNaive;
    }

    @Override
    public void undoableEditHappened(UndoableEditEvent event) {
        if(!notSoNaive){
            super.undoableEditHappened(event);
        }
    }

    @Override
    public void undoEditHappened(UndoableEditEvent event) {
        if(!notSoNaive){
            super.undoEditHappened(event);
        }

    }

}
