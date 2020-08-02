package org.openmarkov.learning.metric.accuracy;


import org.openmarkov.core.action.AddLinkEdit;
import org.openmarkov.core.action.BaseLinkEdit;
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

import java.util.*;
import java.util.stream.Collectors;

@MetricType(name = "Accuracy", classConditionedMetric = true)
public class Accuracy extends Metric {


    private double[] freqRootNode;
    private Map<String, double[][]> crossTabs = new HashMap<>();
    private final double ZERO_PROB = 0.000001;
    protected String classVariable;
    protected MetricUtils utils;

    private int[][] training;
    private int[][] test;


    @Override
    public double score(TablePotential nodePotential) {
        List<Variable> variables = new ArrayList<>();
        variables.add(nodePotential.getVariable(1));
        if(!probNet.getLinks().isEmpty()){
            variables.addAll(probNet.getLinks().stream().map(Link::getNode2).map(Node::getVariable).collect(Collectors.toList()));
        }
        return computeNetAccuracy(caseDatabase, probNet, variables);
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



    protected void initCrossTabs(){
        getNonRootNodes().forEach(n ->{
            crossTabs.put(n.getName(), buildProbDistributionForNode(n));
        });
    }


    private int getIndexVariable(String name){
        return caseDatabase.getVariables().indexOf(caseDatabase.getVariable(name));
    }



    private double[][] buildProbDistributionForNode(Node n){
        TablePotential potential = getAbsoluteFrequencies(probNet, caseDatabase, getRootNode(), new ArrayList<>(Arrays.asList(getRootNode().getVariable(), n.getVariable())), 4);
        double[][] crossTab = new double[n.getVariable().getNumStates()][getRootNode().getVariable().getNumStates()];
        int rootStates = getRootNode().getVariable().getNumStates();

        for(int i=0; i<n.getVariable().getNumStates();i++){
            crossTab[i]=Arrays.copyOfRange(potential.getValues(), i*rootStates, (i+1)*rootStates);
        }
        return crossTab;
    }

    private int getClassVariableIndex(){
        return caseDatabase.getVariables().indexOf(caseDatabase.getVariable(classVariable));
    }




    public TablePotential getAbsoluteFrequencies(ProbNet probNet, CaseDatabase caseDatabase, Node node,
                                                 List<Variable> variables, int sampleF) {
        int parentsConfigurations = 1;
        int numValues = node.getVariable().getNumStates();
        // We miss the first one as it is the node itself, not one of its parents
        int[] indexesOfParents = new int[variables.size() - 1];
        for (int i = 0; i < indexesOfParents.length; ++i) {
            indexesOfParents[i] = caseDatabase.getVariables().indexOf(variables.get(i + 1));
            parentsConfigurations *= variables.get(i + 1).getNumStates();
        }
        TablePotential absoluteFreqPotential = new TablePotential(variables, PotentialRole.CONDITIONAL_PROBABILITY);
        double[] absoluteFreqs = absoluteFreqPotential.getValues();
        // Initialize the table
        for (int i = 0; i < parentsConfigurations * numValues; i++) {
            absoluteFreqs[i] = 0;
        }
        variables.remove(0);
        // Compute the absolute frequencies
        int iCPT;
        int iParent, iNode = caseDatabase.getVariables().indexOf(node.getVariable());
        int[][] cases = this.training;
        List<Node> nodes = probNet.getNodes(variables);
        for (int i = 0; i < cases.length; i++) {
            iCPT = 0;
            for (int j = 0; j < nodes.size(); ++j) {
                iParent = indexesOfParents[j];
                iCPT = iCPT * nodes.get(j).getVariable().getNumStates() + cases[i][iParent];
            }
            if (numValues * iCPT + cases[i][iNode] >= absoluteFreqs.length)
                System.out.println("fdx");

            absoluteFreqs[numValues * iCPT + cases[i][iNode]]++;
        }
        return absoluteFreqPotential;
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


/*    private static int[][] getSampleRecords(CaseDatabase cdb, int sampleFraction){
        int sampleSize = cdb.getNumCases()/sampleFraction;
        int maxCase = new Random().nextInt(cdb.getNumCases()-sampleSize-1);
        return Arrays.copyOfRange(cdb.getCases(), maxCase, maxCase+sampleSize);
    }*/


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


    @Override
    protected void initCache() {
        this.cache = new Cache();
        initializeDatasets(caseDatabase, 10);
        utils = new MetricUtils(probNet, classVariable);
        cachedNodeScores = new HashMap<String, Double>();
        cache.flush(probNet);
        cachedScore = 0;
        this.freqRootNode=(this.freqRootNode==null)?Util.getAbsoluteFreq(probNet, caseDatabase, getRootNode()).getValues():this.freqRootNode;

        getNonRootNodes().forEach(n ->{
            crossTabs.put(n.getName(), buildProbDistributionForNode(n));
        });

        getNonRootNodes().forEach(node ->{
            BaseLinkEdit edit = new AddLinkEdit(probNet, getRootNode().getVariable(), node.getVariable(), true);
            cache.cacheScore(edit, this.scoreEdit(edit, false));
        });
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
        return score(getAbsoluteFrequencies(probNet, caseDatabase, getRootNode(), new ArrayList<>(Arrays.asList(getRootNode().getVariable(), edition.getVariable2())), 4 ));
    }

    protected double score(AddLinkEdit edition, boolean change) {
        return scoreEdit(edition, change);
    }

    protected double score(RemoveLinkEdit edition, boolean change) {
        return scoreEdit(edition, change);
    }

    protected List<Variable> getNonRootVariables(){
        return utils.getNonRootVariables();
    }

    protected List<Node> getNonRootNodes(){
        return utils.getNonRootNodes();
    }

    protected Node getRootNode(){
        return utils.getRootNode();
    }

    public void setClassVariable(String classVariable) {
        this.classVariable = classVariable;
    }


}

/*    public void Accuracys(ProbNet probNet, CaseDatabase cdb, String classVariable){
        //super();
        this.probNet = probNet;
        this.classVariable = classVariable;
        this.caseDatabase=cdb;
        utils = new MetricUtils(probNet, classVariable);
        this.freqRootNode=Util.getAbsoluteFreq(probNet, caseDatabase, getRootNode()).getValues();
        //freqTable  = new double[getNonRootNodes().size()][][];
        initCrossTabs();
    }*/